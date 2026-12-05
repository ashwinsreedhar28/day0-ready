"""End-to-end tests for bench/agent_bench.py against a local fake SSE server."""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import agent_bench as ab  # noqa: E402


def _start_fake_bench_server():
    lock = threading.Lock()
    seen_sys = set()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req["messages"]
            sys_text = msgs[0]["content"]
            prompt_toks = sum(len(m.get("content") or "") for m in msgs) // 4
            with lock:
                hit = sys_text in seen_sys
                seen_sys.add(sys_text)
            cached = int((len(sys_text) // 4) * 0.95) if hit else 0

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Checked ", "telemetry: ", "all ", "healthy."):
                evt = {"choices": [{"delta": {"content": tok}}]}
                self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
            final = {
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": prompt_toks,
                    "completion_tokens": 16,
                    "prompt_tokens_details": {"cached_tokens": cached},
                },
            }
            self.wfile.write(f"data: {json.dumps(final)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def test_agent_bench_stable_vs_drift_prefix():
    srv, url = _start_fake_bench_server()
    try:
        stable = ab.run_benchmark(
            base_url=url, api_key="", model="test-m", sessions=3, turns=3,
            prefix_tokens=1024, turn_input_tokens=128, max_tokens=32,
            stagger_ms=0, gpu_hourly_usd=7.99,
        )
        drifted = ab.run_benchmark(
            base_url=url, api_key="", model="test-m", sessions=2, turns=3,
            prefix_tokens=1024, turn_input_tokens=128, max_tokens=32,
            prefix_drift=True, stagger_ms=0, gpu_hourly_usd=7.99,
        )
    finally:
        srv.shutdown()

    s_sum = stable["summary"]
    d_sum = drifted["summary"]
    assert s_sum["requests_ok"] == 9 and s_sum["requests_failed"] == 0
    assert s_sum["warm_prefix_cache_hit_ratio"] > 0.5
    assert d_sum["warm_prefix_cache_hit_ratio"] == 0.0
    assert s_sum["goodput_pct"] == 100.0
    assert s_sum["usd_per_1m_output_tokens"] > 0
    md = ab.format_markdown("test-m", stable["config"], s_sum)
    assert "SLO Goodput" in md and "Prefix cache hit" in md
