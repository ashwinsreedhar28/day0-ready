"""GPU class from weight size, against the smoke runs recorded so far."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import sizing  # noqa: E402


@pytest.mark.parametrize("params,cls", [
    ({"BF16": 8_190_735_360}, "24gb"),        # Qwen/Qwen3-8B: passed on 24 GB
    ({"BF16": 7_615_616_512}, "24gb"),        # IFM/K2-Horizon-7B: passed on 24 GB
    ({"BF16": 39_785_287_456}, "141gb"),      # RecursiveSI/flint: 79.6 GB
    ({"BF16": 30_532_122_624}, "80gb"),       # a 30B dense model: 61 GB
    ({"F8_E4M3": 30_000_000_000, "BF16": 1_000_000_000}, "48gb"),  # fp8 halves it
    ({"BF16": 405_000_000_000}, None),        # multi-GPU
])
def test_pick_class(params, cls):
    assert sizing.pick_class(sizing.weights_gb({"safetensors": {"parameters": params}})) == cls


def test_falls_back_to_weight_file_sizes():
    info = {"siblings": [{"rfilename": "model-00001-of-00002.safetensors", "size": 10_000_000_000},
                         {"rfilename": "model-00002-of-00002.safetensors", "size": 6_000_000_000},
                         {"rfilename": "original/consolidated.pth", "size": 16_000_000_000},  # duplicate copy
                         {"rfilename": "tokenizer.json", "size": 11_000_000}]}
    assert sizing.weights_gb(info) == 16.0


def test_unknown_size():
    assert sizing.weights_gb({"siblings": [{"rfilename": "README.md"}]}) is None


def test_disk_and_cost():
    assert sizing.disk_gb(16.4) == 60
    assert sizing.disk_gb(79.6) == 117
    assert sizing.cost_usd(13.1, "180gb") == 1.89
    assert sizing.cost_usd(60, "141gb", gpu_count=4) == round(5.93 * 4, 2)


def test_kv_bytes_per_token():
    gqa = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096}
    assert sizing.kv_bytes_per_token(gqa, "bf16") == 131072
    assert sizing.kv_bytes_per_token(gqa, "fp8") == 65536
    mla = {"num_hidden_layers": 61, "kv_lora_rank": 512, "qk_rope_head_dim": 64}
    assert sizing.kv_bytes_per_token(mla, "fp8") == 61 * 576


def test_pick_topology_single_and_multi_gpu():
    # Small 8B model at 32K context, 8 concurrent sessions, FP8 KV fits on 24gb or 48gb cleanly.
    t8 = sizing.pick_topology(16.4, kv_bytes_per_tok=65536, max_model_len=32768, concurrency=8, kv_dtype="fp8")
    assert t8["gpu_count"] == 1
    assert t8["parallelism"] == "single"

    # Large 400B FP8 MoE (~400 GB weights) requires multi-GPU DP+EP.
    t400 = sizing.pick_topology(400.0, kv_bytes_per_tok=35136, max_model_len=32768, concurrency=16, kv_dtype="fp8", is_moe=True)
    assert t400 is not None
    assert t400["gpu_count"] >= 4
    assert t400["parallelism"].startswith("DP+EP")

    # Blackwell-only kernel constraint forces 180gb (B200) even when weights fit on H200.
    t_bw = sizing.pick_topology(79.6, kv_bytes_per_tok=65536, max_model_len=32768, concurrency=4, min_sm=100)
    assert t_bw["gpu_class"] == "180gb" and t_bw["gpu_count"] == 1
