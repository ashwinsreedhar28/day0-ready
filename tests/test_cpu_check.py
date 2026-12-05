"""Unit tests for agent-readiness CPU checks (KV profile + tool-template rendering)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "checks"))
import cpu_check  # noqa: E402


def test_kv_profile_gqa():
    # Llama-3-8B-like GQA config: 32 layers, 8 KV heads, head_dim 128.
    cfg = {
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "hidden_size": 4096,
        "max_position_embeddings": 131072,
    }
    p = cpu_check.kv_profile(cfg)
    assert p["kind"] == "gqa"
    assert p["kv_bytes_per_token_bf16"] == 2 * 32 * 8 * 128 * 2  # 131,072 bytes/tok
    assert p["kv_bytes_per_token_fp8"] == 2 * 32 * 8 * 128
    assert p["kv_gb_32k_fp8"] == round(p["kv_bytes_per_token_fp8"] * 32768 / 1e9, 2)
    assert p["transfer_ms_32k_fp8_rdma50"] < p["transfer_ms_32k_fp8_eth1"]


def test_kv_profile_mla():
    # DeepSeek-V3-like MLA config: 61 layers, kv_lora_rank=512, qk_rope_head_dim=64.
    cfg = {
        "num_hidden_layers": 61,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "max_position_embeddings": 163840,
    }
    p = cpu_check.kv_profile(cfg)
    assert p["kind"] == "mla"
    assert p["kv_bytes_per_token_fp8"] == 61 * (512 + 64)
    assert p["kv_bytes_per_token_bf16"] == 2 * p["kv_bytes_per_token_fp8"]


def test_kv_profile_hybrid_linear_and_multimodal():
    # Qwen3.5/3.6-style multimodal config with nested text_config and 3:1 Gated DeltaNet:full attention.
    cfg = {
        "text_config": {
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "layer_types": ["linear_attention"] * 30 + ["full_attention"] * 10,
            "max_position_embeddings": 262144,
        }
    }
    p = cpu_check.kv_profile(cfg)
    assert p["kind"] == "hybrid_linear"
    assert p["attn_layers"] == 10 and p["linear_layers"] == 30
    assert p["kv_bytes_per_token_bf16"] == 2 * 10 * 2 * 256 * 2


def test_tool_template_check_detects_hermes_and_think():
    class FakeTok:
        chat_template = "{% if tools %}<tool_call>{{ tools }}</tool_call>{% endif %}<think></think>"

        def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=True):
            return f"tools={tools!r} msgs={messages!r}"

    res = cpu_check.tool_template_check(FakeTok())
    assert res["has_chat_template"] is True
    assert res["renders_tools"] is True
    assert res["renders_tool_result"] is True
    assert res["has_think_token"] is True
    assert res["parser_hints"]["tool_call_parser"] == "hermes"
    assert res["parser_hints"]["reasoning_parser"] == "deepseek_r1_or_qwen3"


def test_tool_template_check_missing_template():
    class BareTok:
        chat_template = None

    res = cpu_check.tool_template_check(BareTok())
    assert res["has_chat_template"] is False
    assert res["renders_tools"] is False
