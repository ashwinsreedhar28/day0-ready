"""5-probe agent readiness smoke suite against any OpenAI-compatible endpoint.

    python3 pipeline/agent_smoke.py --base-url http://127.0.0.1:8000/v1 \
        --model Qwen/Qwen3-8B [--api-key $API_KEY] [--out data/smoke/agent-qwen3.json]

Runs five targeted probes on a warm endpoint (vLLM, SGLang, Runpod Load Balancer,
or LiteLLM proxy) to catch the failures that break agents even when basic chat passes:

  1. streaming_chat        SSE streaming works cleanly, measures TTFT / TPOT.
  2. single_tool_call      MCP-style tool schema -> valid JSON tool_calls, no raw tag leak.
  3. parallel_tool_call    Multi-pod query -> detects parallel tool-calling capability.
  4. multi_turn_tool       Assistant tool_call + tool result -> clean continuation & reasoning separation.
  5. prefix_cache_hit      Two turns sharing a deterministic ~3K-token system+MCP prefix ->
                           verifies cached_tokens > 0 and warm TTFT drop.

Stdlib only (http.client + json). Emits a JSON report + a LiteLLM-ready capabilities block.
"""

import argparse
import http.client
import json
import os
import re
import ssl
import sys
import time
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

UA = "day0-ready-agent-smoke/0.1"

RAW_TOOL_LEAK_RE = re.compile(
    r"(<tool_call>|</tool_call>|<function=|\[TOOL_CALLS\]|<｜tool▁calls▁begin｜>)",
    re.IGNORECASE,
)
RAW_THINK_LEAK_RE = re.compile(r"(<think>|</think>)", re.IGNORECASE)

MCP_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_pod_status",
            "description": "Return current status, GPU utilization, and memory usage for a Runpod pod ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pod_id": {"type": "string", "description": "Unique pod identifier, e.g. pod_abc123"}
                },
                "required": ["pod_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restart_pod",
            "description": "Restart an unhealthy GPU pod.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pod_id": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["pod_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query time-series telemetry for an inference endpoint.",
            "parameters": {
                "type": "object",
                "properties": {
                    "endpoint_id": {"type": "string"},
                    "metric": {"type": "string", "enum": ["ttft_ms", "tpot_ms", "kv_cache_pct", "queue_depth"]},
                },
                "required": ["endpoint_id", "metric"],
            },
        },
    },
]


def _parse_url(base_url, path):
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname
    port = parsed.port or (443 if scheme == "https" else 80)
    full_path = parsed.path.rstrip("/") + "/" + path.lstrip("/")
    return scheme, host, port, full_path


def _connect(scheme, host, port, timeout):
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
    return http.client.HTTPConnection(host, port, timeout=timeout)


def chat_request(base_url, api_key, payload, stream=False, timeout=120):
    """Send a /chat/completions request and collect content, reasoning, tool_calls, usage, and timings."""
    scheme, host, port, path = _parse_url(base_url, "/chat/completions")
    body = dict(payload)
    body["stream"] = stream
    if stream:
        body.setdefault("stream_options", {"include_usage": True})

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if stream else "application/json",
        "User-Agent": UA,
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    t0 = time.perf_counter()
    conn = _connect(scheme, host, port, timeout)
    try:
        conn.request("POST", path, body=json.dumps(body).encode("utf-8"), headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status < 200 or status >= 300:
            err_body = resp.read().decode("utf-8", errors="replace")[:800]
            return {"ok": False, "status": status, "error": err_body, "e2e_ms": round((time.perf_counter() - t0) * 1000, 1)}

        if not stream:
            raw = resp.read().decode("utf-8", errors="replace")
            e2e_ms = round((time.perf_counter() - t0) * 1000, 1)
            data = json.loads(raw)
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            return {
                "ok": True,
                "status": status,
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage") or {},
                "ttft_ms": e2e_ms,
                "e2e_ms": e2e_ms,
                "tpot_ms": None,
                "chunks": 1,
            }

        content_parts = []
        reasoning_parts = []
        tc_acc = {}  # index -> {"id": ..., "type": ..., "function": {"name": ..., "arguments": ...}}
        usage = {}
        finish_reason = None
        first_token_t = None
        token_times = []
        chunks = 0
        saw_done = False

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            chunks += 1
            if evt.get("usage"):
                usage = evt["usage"]
            choices = evt.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            text_delta = delta.get("content") or ""
            reason_delta = delta.get("reasoning_content") or delta.get("reasoning") or ""
            tc_deltas = delta.get("tool_calls") or []
            if text_delta or reason_delta or tc_deltas:
                now = time.perf_counter()
                if first_token_t is None:
                    first_token_t = now
                token_times.append(now)
            if text_delta:
                content_parts.append(text_delta)
            if reason_delta:
                reasoning_parts.append(reason_delta)
            for td in tc_deltas:
                idx = td.get("index", 0)
                slot = tc_acc.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if td.get("id"):
                    slot["id"] = td["id"]
                if td.get("type"):
                    slot["type"] = td["type"]
                fn = td.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]

        t_end = time.perf_counter()
        ttft_ms = round(((first_token_t or t_end) - t0) * 1000, 1)
        e2e_ms = round((t_end - t0) * 1000, 1)
        out_tokens = usage.get("completion_tokens") or max(len(token_times), 1)
        tpot_ms = None
        if first_token_t is not None and out_tokens > 1:
            tpot_ms = round(((t_end - first_token_t) * 1000) / (out_tokens - 1), 2)

        return {
            "ok": True,
            "status": status,
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": [tc_acc[i] for i in sorted(tc_acc)],
            "finish_reason": finish_reason,
            "usage": usage,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "e2e_ms": e2e_ms,
            "chunks": chunks,
            "saw_done": saw_done,
        }
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "status": 0, "error": f"{type(e).__name__}: {e}", "e2e_ms": round((time.perf_counter() - t0) * 1000, 1)}
    finally:
        conn.close()


def _extract_cached_tokens(usage):
    """Read cached prompt tokens across vLLM / SGLang / OpenAI usage shapes."""
    if not isinstance(usage, dict):
        return 0
    details = usage.get("prompt_tokens_details") or {}
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details["cached_tokens"])
    if usage.get("cached_tokens") is not None:
        return int(usage["cached_tokens"])
    return 0


def _parse_tool_calls(tool_calls):
    """Validate OpenAI tool_calls list and parse JSON arguments."""
    parsed = []
    errors = []
    for i, tc in enumerate(tool_calls or []):
        fn = (tc or {}).get("function") or {}
        name = fn.get("name") or ""
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(raw_args or "{}")
            except Exception as e:  # noqa: BLE001
                errors.append(f"call[{i}] ({name}) invalid JSON args: {e}")
                args = None
        if not name:
            errors.append(f"call[{i}] missing function.name")
        parsed.append({"id": tc.get("id"), "name": name, "arguments": args})
    return parsed, errors


def build_static_agent_prefix(approx_tokens=3072):
    """Deterministic static system + MCP policy prefix (~4 chars/token) to test KV prefix caching."""
    header = (
        "You are an autonomous Runpod infrastructure operations agent. Follow all safety policies strictly.\n"
        "Deterministic reference catalog (do not modify ordering):\n"
    )
    # Build deterministic, non-trivial reference entries so tokenizers don't collapse them into tiny runs.
    lines = [header]
    target_chars = max(1024, int(approx_tokens * 4))
    idx = 0
    while sum(len(x) for x in lines) < target_chars:
        lines.append(
            f"- service_{idx:03d}: region=US-TX-{(idx % 4) + 1} gpu_tier={'B200' if idx % 3 == 0 else 'H200'} "
            f"slo_ttft_ms={300 + (idx % 7) * 50} slo_tpot_ms={12 + (idx % 5) * 2} "
            f"owner=team_{idx % 9} runbook=rb_{idx:03d}_check_kv_and_health\n"
        )
        idx += 1
    return "".join(lines)


def probe_streaming_chat(base_url, api_key, model, timeout=120):
    r = chat_request(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the exact word: READY"}],
            "max_tokens": 256,
            "temperature": 0,
        },
        stream=True,
        timeout=timeout,
    )
    passed = r["ok"] and bool(r.get("content", "").strip() or r.get("reasoning", "").strip())
    return {
        "passed": passed,
        "ttft_ms": r.get("ttft_ms"),
        "tpot_ms": r.get("tpot_ms"),
        "e2e_ms": r.get("e2e_ms"),
        "chunks": r.get("chunks"),
        "saw_done": r.get("saw_done"),
        "finish_reason": r.get("finish_reason"),
        "preview": (r.get("content") or "")[:120],
        "error": r.get("error"),
    }


def probe_single_tool_call(base_url, api_key, model, timeout=120):
    r = chat_request(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are an ops agent. Use the provided tools when asked for live pod data."},
                {"role": "user", "content": "Check the status of pod pod_abc123 using get_pod_status."},
            ],
            "tools": MCP_TOOLS,
            "tool_choice": "auto",
            "max_tokens": 512,
            "temperature": 0,
        },
        stream=True,
        timeout=timeout,
    )
    if not r["ok"]:
        return {"passed": False, "error": r.get("error"), "e2e_ms": r.get("e2e_ms")}
    parsed, parse_errors = _parse_tool_calls(r.get("tool_calls"))
    raw_leak = bool(RAW_TOOL_LEAK_RE.search(r.get("content") or ""))
    matched = any(
        tc["name"] == "get_pod_status"
        and isinstance(tc["arguments"], dict)
        and tc["arguments"].get("pod_id") == "pod_abc123"
        for tc in parsed
    )
    passed = matched and not parse_errors and not raw_leak
    return {
        "passed": passed,
        "tool_calls": parsed,
        "parse_errors": parse_errors,
        "raw_tag_leak": raw_leak,
        "content_preview": (r.get("content") or "")[:160],
        "ttft_ms": r.get("ttft_ms"),
        "e2e_ms": r.get("e2e_ms"),
    }


def probe_parallel_tool_call(base_url, api_key, model, timeout=120):
    r = chat_request(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are an ops agent. Call tools in parallel whenever multiple independent checks are requested."},
                {"role": "user", "content": "Check the status of both pod_alpha and pod_beta right now in parallel."},
            ],
            "tools": MCP_TOOLS,
            "tool_choice": "auto",
            "max_tokens": 768,
            "temperature": 0,
        },
        stream=True,
        timeout=timeout,
    )
    if not r["ok"]:
        return {"passed": False, "parallel_supported": False, "error": r.get("error")}
    parsed, parse_errors = _parse_tool_calls(r.get("tool_calls"))
    pods = {tc["arguments"].get("pod_id") for tc in parsed if isinstance(tc["arguments"], dict)}
    parallel_ok = len(parsed) >= 2 and {"pod_alpha", "pod_beta"}.issubset(pods) and not parse_errors
    return {
        # Treat as capability check (does not fail whole suite if model prefers sequential calls).
        "passed": bool(parsed) and not parse_errors,
        "parallel_supported": parallel_ok,
        "call_count": len(parsed),
        "tool_calls": parsed,
        "parse_errors": parse_errors,
        "e2e_ms": r.get("e2e_ms"),
    }


def probe_multi_turn_tool(base_url, api_key, model, timeout=120):
    r = chat_request(
        base_url,
        api_key,
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are an ops agent. Summarize tool outputs concisely."},
                {"role": "user", "content": "Check the status of pod_abc123."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_status_1",
                            "type": "function",
                            "function": {"name": "get_pod_status", "arguments": '{"pod_id": "pod_abc123"}'},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_status_1",
                    "name": "get_pod_status",
                    "content": json.dumps({"pod_id": "pod_abc123", "status": "RUNNING", "gpu_util_pct": 87}),
                },
            ],
            "tools": MCP_TOOLS,
            "max_tokens": 512,
            "temperature": 0,
        },
        stream=True,
        timeout=timeout,
    )
    if not r["ok"]:
        return {"passed": False, "error": r.get("error")}
    content = r.get("content") or ""
    reasoning = r.get("reasoning") or ""
    mentions_fact = ("running" in content.lower()) or ("87" in content)
    think_leak = bool(RAW_THINK_LEAK_RE.search(content))
    return {
        "passed": mentions_fact and not think_leak,
        "mentions_tool_result": mentions_fact,
        "has_reasoning_field": bool(reasoning.strip()),
        "raw_think_leak": think_leak,
        "content_preview": content[:200],
        "ttft_ms": r.get("ttft_ms"),
        "e2e_ms": r.get("e2e_ms"),
    }


def probe_prefix_cache_hit(base_url, api_key, model, prefix_tokens=3072, timeout=120):
    sys_prefix = build_static_agent_prefix(prefix_tokens)
    base_payload = {
        "model": model,
        "tools": MCP_TOOLS,
        "max_tokens": 256,
        "temperature": 0,
    }
    cold = chat_request(
        base_url,
        api_key,
        {
            **base_payload,
            "messages": [
                {"role": "system", "content": sys_prefix},
                {"role": "user", "content": "Which region hosts service_001? Answer in one short phrase."},
            ],
        },
        stream=True,
        timeout=timeout,
    )
    if not cold["ok"]:
        return {"passed": False, "error": f"cold turn failed: {cold.get('error')}"}

    warm = chat_request(
        base_url,
        api_key,
        {
            **base_payload,
            "messages": [
                {"role": "system", "content": sys_prefix},
                {"role": "user", "content": "Which region hosts service_002? Answer in one short phrase."},
            ],
        },
        stream=True,
        timeout=timeout,
    )
    if not warm["ok"]:
        return {"passed": False, "error": f"warm turn failed: {warm.get('error')}"}

    warm_prompt = int((warm.get("usage") or {}).get("prompt_tokens") or 0)
    warm_cached = _extract_cached_tokens(warm.get("usage"))
    hit_ratio = round(warm_cached / warm_prompt, 3) if warm_prompt > 0 else 0.0
    cold_ttft = cold.get("ttft_ms") or 0.0
    warm_ttft = warm.get("ttft_ms") or 0.0
    speedup = round(cold_ttft / warm_ttft, 2) if warm_ttft > 0 else None
    ttft_proved_hit = (speedup is not None and speedup >= 1.8 and cold_ttft >= 120.0)
    passed = (warm_cached > 0) or ttft_proved_hit
    if warm_cached > 0:
        hint = None
    elif ttft_proved_hit:
        hint = (
            f"KV cache hit confirmed by {speedup}x TTFT speedup ({cold_ttft}ms -> {warm_ttft}ms), "
            "but server omitted usage.prompt_tokens_details.cached_tokens (check LiteLLM cached-token billing!)."
        )
    else:
        hint = (
            "cached_tokens=0 and no TTFT speedup on warm turn: check --enable-prefix-caching, "
            "dynamic system prompt fields, or hybrid linear-attention cache align mode."
        )

    return {
        "passed": passed,
        "prompt_tokens": warm_prompt,
        "warm_cached_tokens": warm_cached,
        "usage_reports_cached_tokens": warm_cached > 0,
        "cache_hit_ratio": hit_ratio,
        "cold_ttft_ms": cold_ttft,
        "warm_ttft_ms": warm_ttft,
        "ttft_speedup": speedup,
        "hint": hint,
    }


def run_suite(base_url, api_key, model, prefix_tokens=3072, timeout=120):
    probes = {
        "streaming_chat": probe_streaming_chat(base_url, api_key, model, timeout=timeout),
        "single_tool_call": probe_single_tool_call(base_url, api_key, model, timeout=timeout),
        "parallel_tool_call": probe_parallel_tool_call(base_url, api_key, model, timeout=timeout),
        "multi_turn_tool": probe_multi_turn_tool(base_url, api_key, model, timeout=timeout),
        "prefix_cache_hit": probe_prefix_cache_hit(base_url, api_key, model, prefix_tokens=prefix_tokens, timeout=timeout),
    }
    required = ("streaming_chat", "single_tool_call", "multi_turn_tool", "prefix_cache_hit")
    passed = all(probes[k]["passed"] for k in required)
    capabilities = {
        "streaming_ok": probes["streaming_chat"]["passed"],
        "supports_function_calling": probes["single_tool_call"]["passed"],
        "supports_parallel_function_calling": bool(probes["parallel_tool_call"].get("parallel_supported")),
        "supports_reasoning": bool(probes["multi_turn_tool"].get("has_reasoning_field")),
        "supports_prompt_caching": probes["prefix_cache_hit"]["passed"],
        "raw_tag_leak": bool(
            probes["single_tool_call"].get("raw_tag_leak") or probes["multi_turn_tool"].get("raw_think_leak")
        ),
        "prefix_cache_hit_ratio": probes["prefix_cache_hit"].get("cache_hit_ratio"),
        "cold_ttft_ms": probes["prefix_cache_hit"].get("cold_ttft_ms"),
        "warm_ttft_ms": probes["prefix_cache_hit"].get("warm_ttft_ms"),
    }
    return {
        "model": model,
        "base_url": base_url,
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "passed": passed,
        "capabilities": capabilities,
        "probes": probes,
    }


def main():
    ap = argparse.ArgumentParser(description="5-probe agent readiness smoke suite for OpenAI-compatible endpoints.")
    ap.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--prefix-tokens", type=int, default=3072, help="approx static prefix size for cache probe")
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--out", help="optional path to write JSON report")
    a = ap.parse_args()

    res = run_suite(a.base_url, a.api_key, a.model, prefix_tokens=a.prefix_tokens, timeout=a.timeout)
    text = json.dumps(res, indent=2)
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n")
    print(text)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
