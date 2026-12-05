"""CPU-only readiness checks, run inside a built worker image.

    docker run --rm --entrypoint python3 -v "$PWD/checks:/checks" -v "$PWD/out:/out" \
        IMAGE /checks/cpu_check.py MODEL_ID

No GPU and no weights: it fetches config and tokenizer files only. It catches
the startup failures seen on real endpoints in study/ before any GPU is spent:

  unsupported            vLLM can't resolve the architecture (Qwen3.5 on vLLM 0.16.0)
  transformers_too_old   transformers can't parse the config (Gemma 4 on v2.17.0)
  needs_remote_code      config ships custom code (K2-Horizon); retried with it on

Each step is recorded separately so one failure doesn't hide the others.
Writes /out/result.json and prints it as the last line.
"""

import json
import sys
import time
import traceback
from pathlib import Path


def step(result, name, fn):
    t0 = time.time()
    try:
        value = fn()
        result["steps"][name] = {"ok": True, "value": value, "s": round(time.time() - t0, 1)}
        return value
    except Exception as e:  # noqa: BLE001 - every failure is data here
        msg = f"{type(e).__name__}: {e}"
        result["steps"][name] = {"ok": False, "error": msg[:2000], "s": round(time.time() - t0, 1),
                                 "trace_tail": traceback.format_exc().splitlines()[-3:]}
        return None


def versions():
    import torch
    import transformers
    import vllm

    return {"vllm": vllm.__version__, "transformers": transformers.__version__, "torch": torch.__version__}


def hub_config(model):
    from huggingface_hub import hf_hub_download

    cfg = json.loads(Path(hf_hub_download(model, "config.json")).read_text())
    return {"architectures": cfg.get("architectures") or [], "model_type": cfg.get("model_type"),
            "auto_map": sorted((cfg.get("auto_map") or {}).keys()), "_raw": cfg}


def _text_cfg(cfg):
    """Unwrap multimodal configs (e.g. Gemma 4, Qwen3.5 VL) whose LLM params sit in text_config."""
    return cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg


def kv_profile(cfg):
    """Estimate KV cache bytes/token from config.json (GQA, MLA, or hybrid linear-attention).

    Helps size agentic contexts (32K-128K) and judge whether transferring KV blocks across
    nodes/DRAM beats recomputing prefill.
    """
    tc = _text_cfg(cfg)
    layers = tc.get("num_hidden_layers")
    if not layers:
        return {"kind": "unknown"}

    max_pos = tc.get("max_position_embeddings") or tc.get("max_seq_len")
    kv_lora_rank = tc.get("kv_lora_rank")
    qk_rope_dim = tc.get("qk_rope_head_dim") or 0

    # DeepSeek-V2/V3/R1-style Multi-Head Latent Attention (stores compressed latent + rope key).
    if kv_lora_rank:
        elems_per_tok = layers * (kv_lora_rank + qk_rope_dim)
        kind = "mla"
        attn_layers = layers
        linear_layers = 0
    else:
        layer_types = tc.get("layer_types") or []
        if layer_types:
            linear_layers = sum(1 for t in layer_types if any(k in str(t).lower() for k in ("linear", "delta", "mamba", "ssm")))
            attn_layers = len(layer_types) - linear_layers
        else:
            linear_layers = 0
            attn_layers = layers

        n_heads = tc.get("num_attention_heads") or 1
        n_kv_heads = tc.get("num_key_value_heads") or n_heads
        head_dim = tc.get("head_dim") or ((tc.get("hidden_size") or 0) // n_heads)
        if not head_dim:
            return {"kind": "unknown", "layers": layers, "max_position_embeddings": max_pos}
        elems_per_tok = 2 * attn_layers * n_kv_heads * head_dim
        kind = "hybrid_linear" if linear_layers > 0 else "gqa"

    bf16_bpt = elems_per_tok * 2
    fp8_bpt = elems_per_tok
    gb_32k_bf16 = round(bf16_bpt * 32768 / 1e9, 2)
    gb_32k_fp8 = round(fp8_bpt * 32768 / 1e9, 2)
    return {
        "kind": kind,
        "layers": layers,
        "attn_layers": attn_layers,
        "linear_layers": linear_layers,
        "max_position_embeddings": max_pos,
        "kv_bytes_per_token_bf16": bf16_bpt,
        "kv_bytes_per_token_fp8": fp8_bpt,
        "kv_gb_32k_bf16": gb_32k_bf16,
        "kv_gb_32k_fp8": gb_32k_fp8,
        # Rough transfer time for 32K FP8 KV over 50 GB/s (PCIe Gen5 / 400G RDMA) vs 1 GB/s (10G Eth).
        "transfer_ms_32k_fp8_rdma50": round(gb_32k_fp8 / 50 * 1000, 1),
        "transfer_ms_32k_fp8_eth1": round(gb_32k_fp8 / 1 * 1000, 1),
    }


SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_pod_status",
            "description": "Fetch status and GPU metrics for a Runpod pod.",
            "parameters": {
                "type": "object",
                "properties": {"pod_id": {"type": "string"}},
                "required": ["pod_id"],
            },
        },
    }
]

SAMPLE_TOOL_MESSAGES = [
    {"role": "system", "content": "You are an infrastructure agent."},
    {"role": "user", "content": "Check pod p-123."},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "get_pod_status", "arguments": {"pod_id": "p-123"}}}
    ]},
    {"role": "tool", "tool_call_id": "call_1", "name": "get_pod_status", "content": '{"status": "RUNNING"}'},
]


def tool_template_check(tok):
    """Verify the tokenizer's chat template can render MCP-style tools + multi-turn tool results."""
    tmpl = getattr(tok, "chat_template", None)
    if not tmpl:
        return {"has_chat_template": False, "renders_tools": False, "renders_tool_result": False}
    tmpl_str = tmpl if isinstance(tmpl, str) else json.dumps(tmpl)
    out = {
        "has_chat_template": True,
        "mentions_tools": "tools" in tmpl_str,
        "has_think_token": "<think>" in tmpl_str or "</think>" in tmpl_str,
        "has_tool_call_tag": "<tool_call>" in tmpl_str or "tool_call" in tmpl_str,
    }
    try:
        rendered_tools = tok.apply_chat_template(
            SAMPLE_TOOL_MESSAGES[:2], tools=SAMPLE_TOOLS, tokenize=False, add_generation_prompt=True
        )
        out["renders_tools"] = "get_pod_status" in rendered_tools
    except Exception as e:  # noqa: BLE001
        out["renders_tools"] = False
        out["tools_error"] = f"{type(e).__name__}: {e}"[:300]
    try:
        rendered_turn = tok.apply_chat_template(
            SAMPLE_TOOL_MESSAGES, tools=SAMPLE_TOOLS, tokenize=False, add_generation_prompt=True
        )
        out["renders_tool_result"] = "RUNNING" in rendered_turn
    except Exception as e:  # noqa: BLE001
        out["renders_tool_result"] = False
        out["tool_result_error"] = f"{type(e).__name__}: {e}"[:300]

    # Heuristic parser hints to save trial-and-error when launching vLLM.
    hints = {}
    if "<tool_call>" in tmpl_str:
        hints["tool_call_parser"] = "hermes"
    elif "[TOOL_CALLS]" in tmpl_str:
        hints["tool_call_parser"] = "mistral"
    elif "<|python_tag|>" in tmpl_str:
        hints["tool_call_parser"] = "llama3_json"
    elif "<｜tool▁calls▁begin｜>" in tmpl_str:
        hints["tool_call_parser"] = "deepseek_v3"
    if "<think>" in tmpl_str:
        hints["reasoning_parser"] = "deepseek_r1_or_qwen3"
    if hints:
        out["parser_hints"] = hints
    return out


def vllm_parsers():
    """List tool-call and reasoning parsers built into this image's vLLM."""
    out = {}
    for mod in ("vllm.tool_parsers", "vllm.entrypoints.openai.tool_parsers"):
        try:
            m = __import__(mod, fromlist=["ToolParserManager"])
            out["tool_parsers"] = sorted(m.ToolParserManager.list_registered())
            break
        except Exception:  # noqa: BLE001
            pass
    try:
        from vllm.reasoning import ReasoningParserManager
        out["reasoning_parsers"] = sorted(ReasoningParserManager.list_registered())
    except Exception:  # noqa: BLE001
        pass
    return out


def registry_has(archs):
    from vllm import ModelRegistry

    supported = set(ModelRegistry.get_supported_archs())
    return {a: a in supported for a in archs}


def transformers_config(model):
    from transformers import AutoConfig

    return type(AutoConfig.from_pretrained(model)).__name__


def vllm_model_config(model, remote):
    from vllm.config import ModelConfig

    mc = ModelConfig(model=model, trust_remote_code=remote)
    out = {"trust_remote_code": remote}
    for attr in ("architecture", "architectures", "model_impl", "runner_type"):
        if hasattr(mc, attr):
            out[attr] = str(getattr(mc, attr))
    return out


def tokenizer(model, remote):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=remote)
    return {"class": type(tok).__name__, "vocab": len(tok)}


def classify(r):
    s = r["steps"]
    if not s.get("hub_config", {}).get("ok"):
        err = s.get("hub_config", {}).get("error", "")
        return "gated_or_missing" if any(k in err for k in ("401", "403", "Gated", "gated", "404")) else "hub_error"
    if s.get("vllm_model_config", {}).get("ok") or s.get("vllm_model_config_remote", {}).get("ok"):
        native = any((s.get("registry") or {}).get("value", {}).values())
        remote = bool(s.get("vllm_model_config_remote", {}).get("ok"))
        kind = "native" if native else "fallback"
        return f"{kind}+remote_code" if remote else kind
    err = (s.get("vllm_model_config_remote") or s.get("vllm_model_config") or {}).get("error", "")
    if "does not recognize this architecture" in err or "Transformers does not recognize" in err:
        return "transformers_too_old"
    if "are not supported for now" in err:
        return "unsupported"
    return "error"


def main():
    model = sys.argv[1]
    r = {"model": model, "checked_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "steps": {}}
    step(r, "versions", versions)
    cfg = step(r, "hub_config", lambda: hub_config(model))
    if cfg:
        raw_cfg = cfg.pop("_raw", {})
        step(r, "kv_profile", lambda: kv_profile(raw_cfg))
        step(r, "registry", lambda: registry_has(cfg["architectures"]))
        step(r, "transformers_config", lambda: transformers_config(model))
        step(r, "vllm_model_config", lambda: vllm_model_config(model, False))
        err = r["steps"]["vllm_model_config"].get("error", "")
        remote = bool(cfg["auto_map"]) and "trust_remote_code" in err
        if remote:
            step(r, "vllm_model_config_remote", lambda: vllm_model_config(model, True))
        tok_obj = {}

        def _load_tok():
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model, trust_remote_code=remote)
            tok_obj["tok"] = tok
            return {"class": type(tok).__name__, "vocab": len(tok)}

        step(r, "tokenizer", _load_tok)
        if "tok" in tok_obj:
            step(r, "tool_template", lambda: tool_template_check(tok_obj["tok"]))
        step(r, "vllm_parsers", vllm_parsers)
    r["verdict"] = classify(r)
    out = Path("/out")
    if out.is_dir():
        (out / "result.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
