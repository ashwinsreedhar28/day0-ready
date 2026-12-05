"""Pick the smallest single-GPU class that should hold a model, from its weight size.

Weight bytes come from the Hugging Face API: the safetensors parameter count per
dtype when the repo has it, otherwise the sizes of its weight files. A class
fits when the weights take at most HEADROOM of its VRAM; the rest is KV cache
at MAX_MODEL_LEN=4096 plus activations. Checked against the smoke runs so far:
Qwen3-8B (16.4 GB) and K2-Horizon-7B passed on 24 GB, and flint (79.6 GB) needs
a 141 GB card at least.
"""

import json
import math
import urllib.parse
import urllib.request

VRAM_GB = {"24gb": 24, "48gb": 48, "80gb": 80, "141gb": 141, "180gb": 180}
# Highest listed Serverless rate among the GPU types in each class (runpod.io/pricing,
# 2026-10-21), so cost estimates are upper bounds.
PRICE_PER_HR = {"24gb": 1.10, "48gb": 1.75, "80gb": 4.79, "141gb": 5.93, "180gb": 8.64}
# Highest CUDA compute capability available in each class (Ada=89, Hopper=90, Blackwell=100).
CLASS_MAX_SM = {"24gb": 89, "48gb": 89, "80gb": 90, "141gb": 90, "180gb": 100}
VALID_GPU_COUNTS = (1, 2, 4, 8)
HEADROOM = 0.80
KV_DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1}
DTYPE_BYTES = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "U32": 4, "BF16": 2, "F16": 2, "I16": 2, "U16": 2,
               "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1, "F4": 0.5, "F6_E2M3": 0.75,
               "F6_E3M2": 0.75}
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
UA = "day0-ready/0.1 (+https://github.com/ashwinsreedhar28/day0-ready)"


def hf_model_info(model):
    url = f"https://huggingface.co/api/models/{urllib.parse.quote(model, safe='/')}?blobs=true"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=30) as r:
        return json.loads(r.read())


def weights_gb(info):
    """Weight size in GB (1e9 bytes), or None if the API says nothing usable."""
    params = (info.get("safetensors") or {}).get("parameters") or {}
    if params:
        return sum(n * DTYPE_BYTES.get(dtype.upper(), 2) for dtype, n in params.items()) / 1e9
    sizes = [s.get("size") or 0 for s in info.get("siblings") or []
             if s.get("rfilename", "").endswith(WEIGHT_SUFFIXES) and "/" not in s.get("rfilename", "")]
    return sum(sizes) / 1e9 if any(sizes) else None


def pick_class(gb):
    """Smallest class whose VRAM holds the weights with headroom, or None (multi-GPU)."""
    for cls, vram in VRAM_GB.items():
        if gb <= HEADROOM * vram:
            return cls
    return None


def disk_gb(gb):
    """Container disk: weights land there without a network volume, plus the ~20 GB image."""
    return max(60, math.ceil(gb * 1.15 + 25))


def cost_usd(minutes, gpu_class, gpu_count=1):
    return round(minutes / 60 * PRICE_PER_HR[gpu_class] * gpu_count, 2)


def kv_bytes_per_token(cfg, kv_dtype="bf16"):
    """KV cache bytes per token from HF config.json (handles GQA, MLA, and hybrid linear-attn)."""
    tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    layers = tc.get("num_hidden_layers")
    if not layers:
        return None
    elem_bytes = KV_DTYPE_BYTES.get(kv_dtype.lower(), 2)
    kv_lora_rank = tc.get("kv_lora_rank")
    if kv_lora_rank:
        return layers * (kv_lora_rank + (tc.get("qk_rope_head_dim") or 0)) * elem_bytes
    layer_types = tc.get("layer_types") or []
    if layer_types:
        attn_layers = sum(
            1 for t in layer_types
            if not any(k in str(t).lower() for k in ("linear", "delta", "mamba", "ssm"))
        )
    else:
        attn_layers = layers
    n_heads = tc.get("num_attention_heads") or 1
    n_kv_heads = tc.get("num_key_value_heads") or n_heads
    head_dim = tc.get("head_dim") or ((tc.get("hidden_size") or 0) // n_heads)
    if not head_dim:
        return None
    return 2 * attn_layers * n_kv_heads * head_dim * elem_bytes


def pick_topology(
    gb,
    kv_bytes_per_tok=None,
    max_model_len=32768,
    concurrency=8,
    kv_dtype="bf16",
    min_sm=None,
    is_moe=False,
    usable_vram_frac=0.88,
):
    """Pick the cheapest (gpu_class, gpu_count, parallelism) topology for agentic contexts.

    Unlike pick_class() (which assumes a single GPU at 4K context), this accounts for
    long-context KV pools (32K-128K), multi-GPU sharding (1/2/4/8 GPUs), and compute
    capability constraints (e.g. min_sm=89 for FP8, min_sm=100 for NVFP4/Blackwell MoE).
    """
    if gb is None:
        return None
    # If kv_bytes_per_tok isn't known, reserve a conservative 20% KV+activation buffer.
    kv_gb = (kv_bytes_per_tok * max_model_len * concurrency / 1e9) if kv_bytes_per_tok else (0.20 * gb)
    # Activation + CUDA graph + runtime overhead (scales modestly with model size).
    overhead_gb = max(2.0, 0.06 * gb)
    needed_gb = gb + kv_gb + overhead_gb

    candidates = []
    for cls, vram in VRAM_GB.items():
        if min_sm and CLASS_MAX_SM[cls] < min_sm:
            continue
        for count in VALID_GPU_COUNTS:
            total_usable = vram * count * usable_vram_frac
            if total_usable >= needed_gb:
                hourly = round(PRICE_PER_HR[cls] * count, 2)
                if count == 1:
                    parallelism = "single"
                elif is_moe and count >= 4:
                    parallelism = f"DP+EP{count}"
                else:
                    parallelism = f"TP{count}"
                candidates.append((hourly, count, {
                    "gpu_class": cls,
                    "gpu_count": count,
                    "parallelism": parallelism,
                    "vram_total_gb": vram * count,
                    "weights_gb": round(gb, 1),
                    "kv_gb": round(kv_gb, 1),
                    "needed_gb": round(needed_gb, 1),
                    "est_hourly_usd": hourly,
                    "kv_dtype": kv_dtype,
                    "max_model_len": max_model_len,
                    "concurrency": concurrency,
                }))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]
