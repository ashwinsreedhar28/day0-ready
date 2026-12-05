"""Tests for bench/profile_triage.py against the real B200 vLLM server logs in bench/flint-b200/."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
import profile_triage as pt  # noqa: E402


def test_triage_real_flint_nvfp4_log():
    log = ROOT / "bench" / "flint-b200" / "serve-nvfp4.log"
    rep = pt.parse_vllm_log(log.read_text(errors="replace"))

    assert "FLASHINFER" in rep["kernels"]["attention"]
    assert any("FlashInferCuteDslNvFp4W4A16LinearKernel" in x for x in rep["kernels"]["linear"])
    assert "TRT-LLM fused MoE" in rep["kernels"]["moe"]
    assert rep["compile"]["torch_compile_supported"] is False
    assert rep["compile"]["cudagraph_override"] == "FULL_DECODE_ONLY"
    assert rep["memory"]["weights_gib"] == 21.84
    assert rep["memory"]["kv_gib"] == 139.72
    assert rep["memory"]["kv_padding_waste_pct"] == 20.0
    assert rep["runtime"]["peak_waiting_reqs"] > 0
    assert rep["runtime"]["peak_kv_usage_pct"] < 50.0
    areas = {f["area"] for f in rep["findings"]}
    assert {"compiler", "cuda_graphs", "kv_memory", "scheduler_prefill"}.issubset(areas)


def test_triage_real_qwen_log():
    log = ROOT / "bench" / "flint-b200" / "serve-qwen.log"
    rep = pt.parse_vllm_log(log.read_text(errors="replace"))

    assert "FlashInfer GDN prefill kernel" in rep["kernels"]["linear_attention"]
    assert rep["compile"]["torch_compile_supported"] is True
    assert rep["compile"]["torch_compile_s"] == 15.09
    assert "PIECEWISE" in rep["compile"]["cudagraph_modes"]
    assert rep["memory"]["mamba_cache_mode"] == "align"
    assert rep["memory"]["kv_tokens"] == 3912727
    md = pt.format_report(str(log), rep)
    assert "ncu" in md and "nsys" in md
