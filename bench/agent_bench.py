"""Multi-turn agentic load & SLO goodput benchmark for OpenAI-compatible servers.

    python3 bench/agent_bench.py --base-url http://127.0.0.1:8000/v1 --model flint \
        --sessions 16 --turns 6 --prefix-tokens 8192 --turn-input-tokens 512 \
        --tool-pause-s 2.0 --gpu-hourly-usd 7.99 --out bench/results/flint-agent.json

Unlike random-prompt synthetic sweeps (`vllm bench serve --dataset-name random`),
this models real agentic serving physics:
  - Shared static system + MCP tool-schema prefix across concurrent sessions
  - Growing multi-turn conversation history (tool calls + tool results)
  - Configurable tool-execution pauses (to stress KV eviction / LMCache offloading)
  - Optional `--prefix-drift` mode to measure the exact cost of prefix-cache busting
  - Reports cold (Turn 1) vs warm (Turn 2+) TTFT, prefix cache hit ratio,
    SLO goodput (TTFT + TPOT), and $/1M tokens at actual throughput.

Stdlib only. Output JSON feeds directly into `pipeline/litellm_spec.py --bench-json`.
"""

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import agent_smoke as asm  # noqa: E402


def percentile(values, p):
    """Linear-interpolated percentile over a non-empty list of numbers."""
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return round(xs[0], 2)
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(xs[int(k)], 2)
    return round(xs[f] + (xs[c] - xs[f]) * (k - f), 2)


def make_turn_payload(session_id, turn_idx, approx_tokens=256):
    """Deterministic tool-output/user observation block (~4 chars/token) for turn t."""
    lines = [
        f"Turn {turn_idx} observation for session s{session_id:03d}: "
        f"analyze the latest pod telemetry and summarize next action.\n"
    ]
    target_chars = max(128, int(approx_tokens * 4))
    i = 0
    while sum(len(x) for x in lines) < target_chars:
        lines.append(
            f"  log[{session_id}:{turn_idx}:{i:03d}] worker=w{(session_id + i) % 8} "
            f"kv_pct={35 + ((turn_idx * 7 + i) % 55)} queue={(i + turn_idx) % 6} "
            f"ttft_ms={180 + (i * 13) % 420} status=OK\n"
        )
        i += 1
    return "".join(lines)


def run_session(
    session_id,
    base_url,
    api_key,
    model,
    static_prefix,
    turns,
    turn_input_tokens,
    max_tokens,
    tool_pause_s,
    prefix_drift,
    unique_session_prefix,
    stagger_s,
    timeout,
    include_tools,
):
    """Execute one sequential multi-turn agent session and return per-turn records."""
    if stagger_s > 0:
        time.sleep(stagger_s)

    base_prefix = f"[workspace=repo_agent_{session_id:03d}]\n" + static_prefix if unique_session_prefix else static_prefix
    history = []
    records = []
    for turn in range(turns):
        if turn > 0 and tool_pause_s > 0:
            time.sleep(tool_pause_s)

        sys_text = base_prefix
        if prefix_drift:
            # Simulates a buggy harness injecting a changing timestamp at the top of the prompt.
            sys_text = f"[ts={time.time():.6f} session={session_id} turn={turn}]\n" + base_prefix

        user_msg = {"role": "user", "content": make_turn_payload(session_id, turn, turn_input_tokens)}
        messages = [{"role": "system", "content": sys_text}, *history, user_msg]

        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
        if include_tools:
            payload["tools"] = asm.MCP_TOOLS

        res = asm.chat_request(base_url, api_key, payload, stream=True, timeout=timeout)
        usage = res.get("usage") or {}
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        cached_toks = asm._extract_cached_tokens(usage)
        comp_toks = int(usage.get("completion_tokens") or 0)

        rec = {
            "session_id": session_id,
            "turn": turn,
            "ok": res["ok"],
            "status": res.get("status"),
            "error": res.get("error"),
            "ttft_ms": res.get("ttft_ms"),
            "tpot_ms": res.get("tpot_ms"),
            "e2e_ms": res.get("e2e_ms"),
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "completion_tokens": comp_toks,
            "finish_reason": res.get("finish_reason"),
        }
        records.append(rec)
        if not res["ok"]:
            break

        # Append assistant response (or tool-call summary) so context grows realistically.
        assistant_text = res.get("content") or ""
        if not assistant_text and res.get("tool_calls"):
            assistant_text = json.dumps(res["tool_calls"])
        history.append(user_msg)
        history.append({"role": "assistant", "content": assistant_text[:2000] or "Acknowledged."})

    return records


def summarize(records, wall_s, slo_ttft_ms=1500.0, slo_tpot_ms=25.0, gpu_hourly_usd=None):
    """Aggregate per-turn records into latency, cache-hit, SLO goodput, and $/1M-token metrics."""
    total_reqs = len(records)
    ok_recs = [r for r in records if r["ok"]]
    cold_recs = [r for r in ok_recs if r["turn"] == 0]
    warm_recs = [r for r in ok_recs if r["turn"] > 0]

    def _meets_slo(r):
        if not r["ok"]:
            return False
        ttft_ok = r["ttft_ms"] is not None and r["ttft_ms"] <= slo_ttft_ms
        tpot_ok = (r["tpot_ms"] is None) or (r["tpot_ms"] <= slo_tpot_ms)
        return ttft_ok and tpot_ok

    slo_ok = [r for r in ok_recs if _meets_slo(r)]
    goodput_pct = round(100.0 * len(slo_ok) / total_reqs, 1) if total_reqs else 0.0

    tot_prompt = sum(r["prompt_tokens"] for r in ok_recs)
    tot_cached = sum(r["cached_tokens"] for r in ok_recs)
    tot_comp = sum(r["completion_tokens"] for r in ok_recs)
    warm_prompt = sum(r["prompt_tokens"] for r in warm_recs)
    warm_cached = sum(r["cached_tokens"] for r in warm_recs)

    out_tok_s = round(tot_comp / wall_s, 1) if wall_s > 0 else 0.0
    total_tok_s = round((tot_prompt + tot_comp) / wall_s, 1) if wall_s > 0 else 0.0
    goodput_out_tok_s = round(sum(r["completion_tokens"] for r in slo_ok) / wall_s, 1) if wall_s > 0 else 0.0

    out = {
        "requests_total": total_reqs,
        "requests_ok": len(ok_recs),
        "requests_failed": total_reqs - len(ok_recs),
        "wall_s": round(wall_s, 2),
        "prompt_tokens": tot_prompt,
        "cached_tokens": tot_cached,
        "completion_tokens": tot_comp,
        "prefix_cache_hit_ratio": round(tot_cached / tot_prompt, 3) if tot_prompt else 0.0,
        "warm_prefix_cache_hit_ratio": round(warm_cached / warm_prompt, 3) if warm_prompt else 0.0,
        "ttft_cold_p50_ms": percentile([r["ttft_ms"] for r in cold_recs], 50),
        "ttft_warm_p50_ms": percentile([r["ttft_ms"] for r in warm_recs], 50),
        "ttft_p50_ms": percentile([r["ttft_ms"] for r in ok_recs], 50),
        "ttft_p95_ms": percentile([r["ttft_ms"] for r in ok_recs], 95),
        "ttft_p99_ms": percentile([r["ttft_ms"] for r in ok_recs], 99),
        "tpot_p50_ms": percentile([r["tpot_ms"] for r in ok_recs], 50),
        "tpot_p95_ms": percentile([r["tpot_ms"] for r in ok_recs], 95),
        "tpot_p99_ms": percentile([r["tpot_ms"] for r in ok_recs], 99),
        "e2e_p50_ms": percentile([r["e2e_ms"] for r in ok_recs], 50),
        "e2e_p95_ms": percentile([r["e2e_ms"] for r in ok_recs], 95),
        "output_tok_s": out_tok_s,
        "total_tok_s": total_tok_s,
        "slo_ttft_ms": slo_ttft_ms,
        "slo_tpot_ms": slo_tpot_ms,
        "goodput_pct": goodput_pct,
        "goodput_output_tok_s": goodput_out_tok_s,
    }
    if gpu_hourly_usd and gpu_hourly_usd > 0:
        per_sec = gpu_hourly_usd / 3600.0
        out["gpu_hourly_usd"] = gpu_hourly_usd
        out["usd_per_1m_total_tokens"] = round(per_sec * 1e6 / total_tok_s, 4) if total_tok_s > 0 else None
        out["usd_per_1m_output_tokens"] = round(per_sec * 1e6 / out_tok_s, 4) if out_tok_s > 0 else None
        out["usd_per_1m_goodput_output_tokens"] = (
            round(per_sec * 1e6 / goodput_out_tok_s, 4) if goodput_out_tok_s > 0 else None
        )
    return out


def format_markdown(model, cfg, summary):
    lines = [
        f"### Agent Benchmark: `{model}`",
        "",
        f"Sessions: {cfg['sessions']} | Turns/session: {cfg['turns']} | "
        f"Prefix: ~{cfg['prefix_tokens']} tok | Tool pause: {cfg['tool_pause_s']} s | "
        f"Prefix drift: {'ON' if cfg['prefix_drift'] else 'OFF'}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Requests (ok / total) | {summary['requests_ok']} / {summary['requests_total']} |",
        f"| Prefix cache hit (overall / warm turns) | {summary['prefix_cache_hit_ratio']*100:.1f}% / {summary['warm_prefix_cache_hit_ratio']*100:.1f}% |",
        f"| TTFT cold p50 / warm p50 / p95 (ms) | {summary['ttft_cold_p50_ms']} / {summary['ttft_warm_p50_ms']} / {summary['ttft_p95_ms']} |",
        f"| TPOT p50 / p95 (ms) | {summary['tpot_p50_ms']} / {summary['tpot_p95_ms']} |",
        f"| Throughput (output / total tok/s) | {summary['output_tok_s']} / {summary['total_tok_s']} |",
        f"| SLO Goodput (TTFT<={summary['slo_ttft_ms']}ms, TPOT<={summary['slo_tpot_ms']}ms) | {summary['goodput_pct']}% |",
    ]
    if summary.get("gpu_hourly_usd"):
        lines.append(
            f"| Cost @ ${summary['gpu_hourly_usd']}/hr ($/1M out / total) | "
            f"${summary['usd_per_1m_output_tokens']} / ${summary['usd_per_1m_total_tokens']} |"
        )
    return "\n".join(lines)


def run_benchmark(
    base_url,
    api_key,
    model,
    sessions=8,
    turns=4,
    prefix_tokens=4096,
    turn_input_tokens=256,
    max_tokens=256,
    tool_pause_s=0.0,
    prefix_drift=False,
    prefix_salt="",
    unique_session_prefix=False,
    stagger_ms=50,
    timeout=180,
    include_tools=True,
    slo_ttft_ms=1500.0,
    slo_tpot_ms=25.0,
    gpu_hourly_usd=None,
):
    static_prefix = asm.build_static_agent_prefix(prefix_tokens)
    if prefix_salt:
        static_prefix = f"[run={prefix_salt}]\n" + static_prefix
    t0 = time.perf_counter()
    all_records = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=sessions) as pool:
        futs = [
            pool.submit(
                run_session,
                sid,
                base_url,
                api_key,
                model,
                static_prefix,
                turns,
                turn_input_tokens,
                max_tokens,
                tool_pause_s,
                prefix_drift,
                unique_session_prefix,
                (sid * stagger_ms) / 1000.0,
                timeout,
                include_tools,
            )
            for sid in range(sessions)
        ]
        for fut in concurrent.futures.as_completed(futs):
            all_records.extend(fut.result())
    wall_s = time.perf_counter() - t0
    all_records.sort(key=lambda r: (r["session_id"], r["turn"]))
    cfg = {
        "sessions": sessions,
        "turns": turns,
        "prefix_tokens": prefix_tokens,
        "turn_input_tokens": turn_input_tokens,
        "max_tokens": max_tokens,
        "tool_pause_s": tool_pause_s,
        "prefix_drift": prefix_drift,
        "unique_session_prefix": unique_session_prefix,
        "include_tools": include_tools,
    }
    summ = summarize(all_records, wall_s, slo_ttft_ms=slo_ttft_ms, slo_tpot_ms=slo_tpot_ms, gpu_hourly_usd=gpu_hourly_usd)
    return {
        "model": model,
        "base_url": base_url,
        "ran_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg,
        "summary": summ,
        "records": all_records,
    }


def main():
    ap = argparse.ArgumentParser(description="Multi-turn agentic load & SLO goodput benchmark.")
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--prefix-tokens", type=int, default=4096)
    ap.add_argument("--turn-input-tokens", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--tool-pause-s", type=float, default=0.0, help="sleep between turns to simulate MCP tool execution")
    ap.add_argument("--prefix-drift", action="store_true", help="inject changing timestamp at prompt start to test cache busting")
    ap.add_argument("--prefix-salt", default="", help="unique run tag prepended once to prevent cross-run KV cache carryover")
    ap.add_argument("--unique-session-prefix", action="store_true", help="give each session a distinct workspace prefix (multi-repo/multi-tenant agents)")
    ap.add_argument("--stagger-ms", type=int, default=50)
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--slo-ttft-ms", type=float, default=1500.0)
    ap.add_argument("--slo-tpot-ms", type=float, default=25.0)
    ap.add_argument("--gpu-hourly-usd", type=float, help="hourly GPU cost to compute $/1M token economics")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--out", help="path to write JSON results")
    a = ap.parse_args()

    res = run_benchmark(
        base_url=a.base_url,
        api_key=a.api_key,
        model=a.model,
        sessions=a.sessions,
        turns=a.turns,
        prefix_tokens=a.prefix_tokens,
        turn_input_tokens=a.turn_input_tokens,
        max_tokens=a.max_tokens,
        tool_pause_s=a.tool_pause_s,
        prefix_drift=a.prefix_drift,
        prefix_salt=a.prefix_salt,
        unique_session_prefix=a.unique_session_prefix,
        stagger_ms=a.stagger_ms,
        timeout=a.timeout,
        include_tools=not a.no_tools,
        slo_ttft_ms=a.slo_ttft_ms,
        slo_tpot_ms=a.slo_tpot_ms,
        gpu_hourly_usd=a.gpu_hourly_usd,
    )
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(format_markdown(a.model, res["config"], res["summary"]))
    return 0 if res["summary"]["requests_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
