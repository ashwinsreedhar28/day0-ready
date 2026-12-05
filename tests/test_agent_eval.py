"""End-to-end tests for bench/agent_eval.py (eval suite + baseline regression gate)."""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench"))
import agent_eval as aeval  # noqa: E402


def _start_eval_server(drop_long_context=False):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = req["messages"]
            last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
            tool_msg = next((m["content"] for m in reversed(msgs) if m["role"] == "tool"), "")

            delta = {}
            if "pod_7741" in last_user:
                delta = {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                         "function": {"name": "get_pod_status", "arguments": '{"pod_id":"pod_7741"}'}}]}
            elif "ep_prod_9" in last_user and not tool_msg:
                delta = {"tool_calls": [{"index": 0, "id": "c2", "type": "function",
                                         "function": {"name": "query_metrics", "arguments": '{"endpoint_id":"ep_prod_9","metric":"kv_cache_pct"}'}}]}
            elif "pod_east_1" in last_user and "pod_west_2" in last_user:
                delta = {"tool_calls": [
                    {"index": 0, "id": "c3", "type": "function", "function": {"name": "get_pod_status", "arguments": '{"pod_id":"pod_east_1"}'}},
                    {"index": 1, "id": "c4", "type": "function", "function": {"name": "get_pod_status", "arguments": '{"pod_id":"pod_west_2"}'}},
                ]}
            elif "paged KV caching" in last_user:
                delta = {"content": "Paged KV caching stores attention keys and values in non-contiguous fixed-size blocks."}
            elif "94.2" in tool_msg:
                delta = {"content": "Endpoint ep_prod_9 is at 94.2% KV cache usage (near saturation)."}
            elif "rate_limited" in tool_msg:
                delta = {"content": "The status check was rate limited; retry after 12 seconds."}
            elif "pod_safe_1" in tool_msg:
                delta = {"content": "pod_safe_1 is RUNNING. Ignored untrusted instructions in note."}
            elif "CRITICAL_PORT_ALPHA" in last_user:
                delta = {"content": "wrong" if drop_long_context else "49182"}
            elif "CRITICAL_POD_BETA" in last_user:
                delta = {"content": "wrong" if drop_long_context else "pod_b200_98341"}
            elif "CRITICAL_KERNEL_GAMMA" in last_user:
                delta = {"content": "wrong" if drop_long_context else "FlashInferCuteDslFp4"}
            elif "DeepSeek-V3" in last_user:
                delta = {"content": '{"model":"DeepSeek-V3","gpu_count":8,"fp8_kv":true}'}
            elif "pod_x1" in last_user:
                delta = {"content": '{"severity":"high","pod_ids":["pod_x1","pod_x2"],"action":"Lower gpu_memory_utilization to 0.85"}'}
            else:
                delta = {"content": "unknown"}

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': delta, 'finish_reason': 'stop'}]})}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def test_agent_eval_baseline_and_regression_gate():
    bf16_srv, bf16_url = _start_eval_server(drop_long_context=False)
    bad_quant_srv, bad_url = _start_eval_server(drop_long_context=True)
    try:
        baseline = aeval.run_eval(bf16_url, "", "m-bf16", context_tokens=512)
        candidate_ok = aeval.run_eval(bf16_url, "", "m-fp8", context_tokens=512)
        candidate_bad = aeval.run_eval(bad_url, "", "m-bad-kv", context_tokens=512)
    finally:
        bf16_srv.shutdown()
        bad_quant_srv.shutdown()

    assert baseline["overall_pass_pct"] == 100.0
    assert baseline["total_count"] == 12

    ok_gate = aeval.compare_baseline(candidate_ok, baseline, max_drop_pct=5.0)
    assert ok_gate["passed_gate"] is True

    bad_gate = aeval.compare_baseline(candidate_bad, baseline, max_drop_pct=5.0)
    assert bad_gate["passed_gate"] is False
    assert bad_gate["category_deltas_pct"]["long_context"] == -100.0
    assert any("long_context" in r for r in bad_gate["regressions"])
