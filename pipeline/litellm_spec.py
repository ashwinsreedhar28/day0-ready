"""Generate ready-to-drop-in LiteLLM model_list entries from day0-ready artifacts.

    python3 pipeline/litellm_spec.py --model RecursiveSI/flint \
        --api-base https://<endpoint>.api.runpod.ai/openai/v1 \
        [--smoke-json data/smoke/agent-flint.json] \
        [--bench-json bench/results/flint-agent.json] [--yaml]

Bridges the Inference/Model Serving seam to the LiteLLM Agent Gateway: turns verified
GPU topology, agent smoke capabilities, and benchmarked $/1M-token goodput into the
exact config block LiteLLM expects (including cached-token pricing & tool capabilities).
"""

import argparse
import json
import sys
from pathlib import Path


def estimate_token_costs(gpu_hourly_usd, output_tok_s, total_tok_s=None, target_util=0.50, cache_discount=0.10):
    """Translate GPU $/hr + measured throughput into per-token LiteLLM pricing estimates.

    Uses target_util (default 50%) so gateway spend budgets reflect realistic fleet
    utilization rather than 100%-saturated synthetic peaks.
    """
    if not gpu_hourly_usd or not output_tok_s or output_tok_s <= 0:
        return {}
    eff_out_tok_s = output_tok_s * target_util
    # Output tokens dominate decode-bound GPU time; prefill is ~3-5x cheaper per token.
    out_per_tok = (gpu_hourly_usd / 3600.0) / eff_out_tok_s
    if total_tok_s and total_tok_s > output_tok_s:
        eff_in_tok_s = (total_tok_s - output_tok_s) * target_util
        in_per_tok = min(out_per_tok, (gpu_hourly_usd / 3600.0) / max(eff_in_tok_s, 1.0))
    else:
        in_per_tok = out_per_tok * 0.25
    return {
        "input_cost_per_token": round(in_per_tok, 10),
        "cache_read_input_token_cost": round(in_per_tok * cache_discount, 10),
        "output_cost_per_token": round(out_per_tok, 10),
    }


def build_litellm_entry(
    model,
    api_base,
    served_model=None,
    alias=None,
    api_key_env="RUNPOD_INFERENCE_API_KEY",
    capabilities=None,
    topology=None,
    bench=None,
    max_input_tokens=32768,
    max_output_tokens=8192,
    timeout_s=120,
):
    """Build a single LiteLLM `model_list` entry dict."""
    served = served_model or model
    model_name = alias or f"runpod/{model.split('/')[-1].lower()}"
    caps = capabilities or {}

    model_info = {
        "mode": "chat",
        "max_input_tokens": int(max_input_tokens),
        "max_output_tokens": int(max_output_tokens),
        "supports_function_calling": bool(caps.get("supports_function_calling", False)),
        "supports_parallel_function_calling": bool(caps.get("supports_parallel_function_calling", False)),
        "supports_reasoning": bool(caps.get("supports_reasoning", False)),
        "supports_prompt_caching": bool(caps.get("supports_prompt_caching", False)),
    }

    if bench:
        summary = bench.get("summary") or bench
        costs = estimate_token_costs(
            gpu_hourly_usd=summary.get("gpu_hourly_usd") or (topology or {}).get("est_hourly_usd"),
            output_tok_s=summary.get("output_tok_s"),
            total_tok_s=summary.get("total_tok_s"),
        )
        model_info.update(costs)
        if summary.get("goodput_pct") is not None:
            model_info["x_runpod_slo_goodput_pct"] = summary["goodput_pct"]
        if summary.get("prefix_cache_hit_ratio") is not None:
            model_info["x_runpod_prefix_cache_hit_ratio"] = summary["prefix_cache_hit_ratio"]

    if topology:
        model_info["x_runpod_topology"] = {
            k: topology[k]
            for k in ("gpu_class", "gpu_count", "parallelism", "est_hourly_usd")
            if k in topology
        }

    return {
        "model_name": model_name,
        "litellm_params": {
            "model": f"openai/{served}",
            "api_base": api_base,
            "api_key": f"os.environ/{api_key_env}",
            "timeout": timeout_s,
            "drop_params": True,
        },
        "model_info": model_info,
    }


def _yaml_scalar(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    s = str(v)
    if any(ch in s for ch in (":", "#", "{", "}", "[", "]", "\n", "'", '"')) or s.strip() != s or not s:
        return json.dumps(s)
    return s


def to_yaml(obj, indent=0):
    """Minimal stdlib YAML serializer for LiteLLM config blocks (no PyYAML dependency)."""
    pad = " " * indent
    if isinstance(obj, dict):
        lines = []
        for k, v in obj.items():
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{k}:")
                lines.append(to_yaml(v, indent + 2))
            else:
                lines.append(f"{pad}{k}: {_yaml_scalar(v)}")
        return "\n".join(lines)
    if isinstance(obj, list):
        lines = []
        for item in obj:
            if isinstance(item, dict) and item:
                first, *rest = list(item.items())
                fk, fv = first
                if isinstance(fv, (dict, list)) and fv:
                    lines.append(f"{pad}- {fk}:")
                    lines.append(to_yaml(fv, indent + 4))
                else:
                    lines.append(f"{pad}- {fk}: {_yaml_scalar(fv)}")
                for rk, rv in rest:
                    if isinstance(rv, (dict, list)) and rv:
                        lines.append(f"{pad}  {rk}:")
                        lines.append(to_yaml(rv, indent + 4))
                    else:
                        lines.append(f"{pad}  {rk}: {_yaml_scalar(rv)}")
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_yaml_scalar(obj)}"


def main():
    ap = argparse.ArgumentParser(description="Generate a LiteLLM model_list config entry.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--served-model")
    ap.add_argument("--alias")
    ap.add_argument("--api-key-env", default="RUNPOD_INFERENCE_API_KEY")
    ap.add_argument("--max-input-tokens", type=int, default=32768)
    ap.add_argument("--max-output-tokens", type=int, default=8192)
    ap.add_argument("--smoke-json", help="optional agent_smoke.py JSON output")
    ap.add_argument("--bench-json", help="optional agent_bench.py JSON output")
    ap.add_argument("--yaml", action="store_true", help="emit LiteLLM YAML instead of JSON")
    a = ap.parse_args()

    caps = json.loads(Path(a.smoke_json).read_text()).get("capabilities") if a.smoke_json else None
    bench = json.loads(Path(a.bench_json).read_text()) if a.bench_json else None
    entry = build_litellm_entry(
        model=a.model,
        api_base=a.api_base,
        served_model=a.served_model,
        alias=a.alias,
        api_key_env=a.api_key_env,
        capabilities=caps,
        bench=bench,
        max_input_tokens=a.max_input_tokens,
        max_output_tokens=a.max_output_tokens,
    )
    payload = {"model_list": [entry]}
    print(to_yaml(payload) if a.yaml else json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
