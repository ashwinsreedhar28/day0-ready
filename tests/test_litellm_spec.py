"""Tests for pipeline/litellm_spec.py (LiteLLM config & token cost generation)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import litellm_spec as lspec  # noqa: E402


def test_estimate_token_costs():
    costs = lspec.estimate_token_costs(gpu_hourly_usd=8.0, output_tok_s=4000, total_tok_s=36000, target_util=0.5)
    assert costs["output_cost_per_token"] > costs["input_cost_per_token"]
    assert costs["cache_read_input_token_cost"] == round(costs["input_cost_per_token"] * 0.10, 10)


def test_build_litellm_entry_and_yaml():
    entry = lspec.build_litellm_entry(
        model="RecursiveSI/flint",
        api_base="https://api.runpod.ai/v2/ep123/openai/v1",
        capabilities={
            "supports_function_calling": True,
            "supports_parallel_function_calling": True,
            "supports_reasoning": True,
            "supports_prompt_caching": True,
        },
        topology={"gpu_class": "180gb", "gpu_count": 1, "parallelism": "single", "est_hourly_usd": 8.64},
        bench={"summary": {"gpu_hourly_usd": 7.99, "output_tok_s": 4130, "total_tok_s": 37169, "goodput_pct": 96.5}},
        max_input_tokens=36864,
    )
    assert entry["model_name"] == "runpod/flint"
    assert entry["litellm_params"]["model"] == "openai/RecursiveSI/flint"
    mi = entry["model_info"]
    assert mi["supports_function_calling"] is True
    assert mi["supports_prompt_caching"] is True
    assert mi["x_runpod_slo_goodput_pct"] == 96.5
    assert mi["output_cost_per_token"] > 0

    yml = lspec.to_yaml({"model_list": [entry]})
    assert "model_list:" in yml
    assert "model_name: runpod/flint" in yml
    assert "supports_function_calling: true" in yml
