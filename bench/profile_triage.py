"""Parse vLLM server logs to diagnose active kernels, graph/compile state, and runtime bottlenecks.

    python3 bench/profile_triage.py bench/flint-b200/serve-nvfp4.log [--json]

Reads startup + runtime telemetry from any vLLM V1/V2 server log and outputs:
  - Active attention, linear/quant, MoE, and linear-attention kernels
  - torch.compile status (duration, cache dir, or unsupported fallback) & CUDA graph mode
  - Model weights GiB, KV pool GiB/tokens, KV padding waste, peak KV %, peak waiting queue
  - Actionable bottleneck findings (prefill-budget bound vs KV-bound vs uncompiled fallback)
  - Ready-to-run `nsys` and `ncu` (Nsight Compute) profiling commands for the detected kernels

Stdlib only.
"""

import argparse
import json
import re
import sys
from pathlib import Path


def parse_vllm_log(text):
    """Extract kernel, compiler, KV, and runtime telemetry from a vLLM server log."""
    kernels = {
        "attention": [],
        "linear": [],
        "moe": [],
        "linear_attention": [],
        "sampler": None,
    }
    compile_info = {
        "torch_compile_supported": True,
        "torch_compile_s": None,
        "compile_cache_dir": None,
        "cudagraph_modes": [],
        "cudagraph_override": None,
    }
    memory = {
        "weights_gib": None,
        "load_s": None,
        "kv_gib": None,
        "kv_tokens": None,
        "max_concurrency_at_max_len": None,
        "kv_padding_waste_pct": None,
        "mamba_cache_mode": None,
    }
    runtime = {
        "samples": 0,
        "peak_prompt_tok_s": 0.0,
        "peak_gen_tok_s": 0.0,
        "peak_running_reqs": 0,
        "peak_waiting_reqs": 0,
        "peak_kv_usage_pct": 0.0,
        "peak_prefix_hit_pct": 0.0,
        "last_prefix_hit_pct": None,
        "preemptions": 0,
    }

    def _add(lst, val):
        v = val.strip()
        if v and v not in lst:
            lst.append(v)

    for line in text.splitlines():
        # Attention backends
        if m := re.search(r"Using (?:backend )?AttentionBackendEnum\.([A-Z0-9_]+)", line):
            _add(kernels["attention"], m.group(1))
        if m := re.search(r"Using ([A-Z0-9_]+) attention backend out of", line):
            _add(kernels["attention"], m.group(1))
        if m := re.search(r"Using (TRTLLM (?:prefill )?attention[^.]*)", line):
            _add(kernels["attention"], m.group(1))

        # Linear / GEMM quant kernels
        if m := re.search(r"Using ([A-Za-z0-9_]+LinearKernel) for ([A-Za-z0-9_ ]+)", line):
            _add(kernels["linear"], f"{m.group(1)} ({m.group(2).strip()})")

        # MoE kernels
        if m := re.search(r"Using ([A-Za-z0-9_ ]+) MoE backend", line):
            _add(kernels["moe"], m.group(1))
        if "TRT-LLM fused MoE" in line:
            _add(kernels["moe"], "TRT-LLM fused MoE")

        # Linear attention / GDN / Mamba
        if m := re.search(r"Using (FlashInfer GDN [a-z]+ kernel)", line):
            _add(kernels["linear_attention"], m.group(1))
        if m := re.search(r"Mamba cache mode is set to '([^']+)'", line):
            memory["mamba_cache_mode"] = m.group(1)

        # Sampler
        if m := re.search(r"Using ([A-Za-z0-9_]+) for top-p & top-k sampling", line):
            kernels["sampler"] = m.group(1)

        # torch.compile & CUDA graphs
        if "`torch.compile` is turned on, but the model" in line and "does not support it" in line:
            compile_info["torch_compile_supported"] = False
        if m := re.search(r"torch\.compile took ([0-9.]+) s", line):
            compile_info["torch_compile_s"] = float(m.group(1))
        if m := re.search(r"Using cache directory: (\S+) for vLLM's torch\.compile", line):
            compile_info["compile_cache_dir"] = m.group(1)
        if m := re.search(r"Overriding to ([A-Z0-9_]+)\.", line):
            compile_info["cudagraph_override"] = m.group(1)
        if m := re.search(r"Capturing CUDA graphs \(([A-Z0-9_]+)\)", line):
            _add(compile_info["cudagraph_modes"], m.group(1))

        # Memory & KV pool
        if m := re.search(r"Model loading took ([0-9.]+) GiB memory and ([0-9.]+) seconds", line):
            memory["weights_gib"] = float(m.group(1))
            memory["load_s"] = round(float(m.group(2)), 2)
        if m := re.search(r"Available KV cache memory: ([0-9.]+) GiB", line):
            memory["kv_gib"] = float(m.group(1))
        if m := re.search(r"GPU KV cache size: ([0-9,]+) tokens, Maximum concurrency for [0-9,]+ tokens per request: ([0-9.]+)x", line):
            memory["kv_tokens"] = int(m.group(1).replace(",", ""))
            memory["max_concurrency_at_max_len"] = float(m.group(2))
        if m := re.search(r"may waste at most ([0-9.]+)% KV cache memory", line):
            memory["kv_padding_waste_pct"] = float(m.group(1))

        # Runtime Engine telemetry lines
        if m := re.search(
            r"Avg prompt throughput:\s*([0-9.]+)\s*tokens/s,\s*Avg generation throughput:\s*([0-9.]+)\s*tokens/s,\s*"
            r"Running:\s*(\d+)\s*reqs,\s*Waiting:\s*(\d+)\s*reqs,\s*GPU KV cache usage:\s*([0-9.]+)%"
            r"(?:,\s*Prefix cache hit rate:\s*([0-9.]+)%)?",
            line,
        ):
            runtime["samples"] += 1
            runtime["peak_prompt_tok_s"] = max(runtime["peak_prompt_tok_s"], float(m.group(1)))
            runtime["peak_gen_tok_s"] = max(runtime["peak_gen_tok_s"], float(m.group(2)))
            runtime["peak_running_reqs"] = max(runtime["peak_running_reqs"], int(m.group(3)))
            runtime["peak_waiting_reqs"] = max(runtime["peak_waiting_reqs"], int(m.group(4)))
            runtime["peak_kv_usage_pct"] = max(runtime["peak_kv_usage_pct"], float(m.group(5)))
            if m.group(6) is not None:
                hit = float(m.group(6))
                runtime["peak_prefix_hit_pct"] = max(runtime["peak_prefix_hit_pct"], hit)
                runtime["last_prefix_hit_pct"] = hit

        if "is preempted" in line.lower() or "preemption" in line.lower():
            if "no preemption" not in line.lower():
                runtime["preemptions"] += 1

    findings = diagnose(kernels, compile_info, memory, runtime)
    return {
        "kernels": kernels,
        "compile": compile_info,
        "memory": memory,
        "runtime": runtime,
        "findings": findings,
        "profiling_commands": suggest_profiling_commands(kernels),
    }


def diagnose(kernels, compile_info, memory, runtime):
    """Turn parsed vLLM telemetry into actionable engine/kernel optimization findings."""
    findings = []
    if not compile_info["torch_compile_supported"]:
        findings.append({
            "severity": "high",
            "area": "compiler",
            "message": "torch.compile is unsupported for this model: prefill and mixed steps run eager/uncompiled.",
            "action": "Check upstream vLLM PRs for compile/piecewise-graph support or register unsupported ops as torch.ops custom ops.",
        })
    if compile_info["cudagraph_override"] == "FULL_DECODE_ONLY":
        findings.append({
            "severity": "medium",
            "area": "cuda_graphs",
            "message": "CUDA graph capture fell back to FULL_DECODE_ONLY (mixed chunked-prefill steps are not graph-captured).",
            "action": "Enable piecewise CUDA graphs once torch.compile works, or isolate long prefills via P/D disaggregation.",
        })
    if (memory.get("kv_padding_waste_pct") or 0) >= 10.0:
        findings.append({
            "severity": "medium",
            "area": "kv_memory",
            "message": f"Hybrid/sliding-window KV padding wastes up to {memory['kv_padding_waste_pct']}% of KV memory.",
            "action": "Enable --kv-cache-dtype fp8 to double effective KV capacity and offset padding waste.",
        })
    if memory.get("mamba_cache_mode"):
        findings.append({
            "severity": "info",
            "area": "prefix_cache",
            "message": f"Hybrid linear-attention model uses Mamba cache mode '{memory['mamba_cache_mode']}'.",
            "action": "Verify multi-turn prefix cache hits with pipeline/agent_smoke.py (block-aligned static prefixes are required).",
        })
    if runtime["samples"] > 0:
        if runtime["peak_waiting_reqs"] > 0 and runtime["peak_kv_usage_pct"] < 75.0:
            findings.append({
                "severity": "high",
                "area": "scheduler_prefill",
                "message": (
                    f"Queueing occurred (peak Waiting={runtime['peak_waiting_reqs']}) while KV cache stayed under "
                    f"{runtime['peak_kv_usage_pct']:.1f}%: bottleneck is prefill compute/chunk budget, not KV capacity."
                ),
                "action": "Sweep larger --max-num-batched-tokens (e.g. 32768), maximize prefix-cache hit rate via prefix_router.py, or split P/D pools (NIXL).",
            })
        if runtime["peak_kv_usage_pct"] >= 85.0 or runtime["preemptions"] > 0:
            findings.append({
                "severity": "high",
                "area": "kv_capacity",
                "message": f"KV cache pressure high (peak {runtime['peak_kv_usage_pct']:.1f}%, preemptions={runtime['preemptions']}).",
                "action": "Enable --kv-cache-dtype fp8 and LMCache Host DRAM KV offloading (deploy/agent-stack/lmcache-config.yaml).",
            })
        if runtime["last_prefix_hit_pct"] is not None and runtime["last_prefix_hit_pct"] < 20.0:
            findings.append({
                "severity": "info",
                "area": "prefix_cache",
                "message": f"Low prefix cache hit rate ({runtime['last_prefix_hit_pct']:.1f}%). Expected for random sweeps; red flag on agent traffic.",
                "action": "On live agent traffic, verify static system+MCP tool prompts and sticky prefix-aware routing.",
            })
    return findings


def suggest_profiling_commands(kernels):
    """Emit ready-to-run nsys (step timeline) and ncu (kernel roofline) commands."""
    filter_hint = ".*(flash|trtllm|moe|gemm|cutlass|gdn).*"
    if kernels.get("linear"):
        filter_hint = ".*(nvfp4|fp8|cutlass|cute|flash|moe).*"
    return {
        "nsys_step_timeline": (
            "nsys profile -o vllm_step --trace=cuda,nvtx,osrt --cuda-graph-trace=node "
            "--capture-range=cudaProfilerApi --stop-on-exit=true <serve_or_bench_cmd>"
        ),
        "ncu_kernel_roofline": (
            f"ncu --set full --import-source on -k 'regex:{filter_hint}' "
            "--launch-skip 20 --launch-count 10 -o kernel_roofline <python_step_script>"
        ),
    }


def format_report(path, report):
    k, c, m, r = report["kernels"], report["compile"], report["memory"], report["runtime"]
    lines = [
        f"## vLLM Profile Triage: `{Path(path).name}`",
        "",
        "### Active Kernels & Execution",
        f"- **Attention:** {', '.join(k['attention']) or 'unknown'}",
        f"- **Linear / Quant:** {', '.join(k['linear']) or 'default BF16/cuBLAS'}",
        f"- **MoE:** {', '.join(k['moe']) or 'none / dense'}",
        f"- **Linear-Attn / SSM:** {', '.join(k['linear_attention']) or 'none'}",
        f"- **torch.compile:** {'ON' if c['torch_compile_supported'] else 'UNSUPPORTED (eager fallback)'}"
        + (f" ({c['torch_compile_s']} s)" if c["torch_compile_s"] is not None else ""),
        f"- **CUDA graphs:** {', '.join(c['cudagraph_modes']) or 'unknown'}"
        + (f" (overridden to {c['cudagraph_override']})" if c["cudagraph_override"] else ""),
        "",
        "### Memory & Runtime Telemetry",
        f"- **Weights:** {m['weights_gib']} GiB (loaded in {m['load_s']} s) | **KV pool:** {m['kv_gib']} GiB ({m['kv_tokens']} tokens)",
        f"- **Peak throughput:** prompt {r['peak_prompt_tok_s']:.0f} tok/s | gen {r['peak_gen_tok_s']:.0f} tok/s",
        f"- **Peak load:** running={r['peak_running_reqs']}, waiting={r['peak_waiting_reqs']}, "
        f"KV usage={r['peak_kv_usage_pct']:.1f}%, last prefix hit={r['last_prefix_hit_pct']}%",
        "",
        "### Findings",
    ]
    for f in report["findings"]:
        lines.append(f"- **[{f['severity'].upper()} / {f['area']}]** {f['message']} -> *{f['action']}*")
    lines += [
        "",
        "### Next-Step Profiling Commands",
        f"- `nsys`: `{report['profiling_commands']['nsys_step_timeline']}`",
        f"- `ncu`: `{report['profiling_commands']['ncu_kernel_roofline']}`",
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Triage vLLM server logs for kernel, graph, and runtime bottlenecks.")
    ap.add_argument("log_file", help="path to vLLM server log")
    ap.add_argument("--json", action="store_true", help="output JSON instead of markdown")
    a = ap.parse_args()

    text = Path(a.log_file).read_text(errors="replace")
    report = parse_vllm_log(text)
    print(json.dumps(report, indent=2) if a.json else format_report(a.log_file, report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
