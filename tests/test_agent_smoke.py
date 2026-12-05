"""End-to-end tests for pipeline/agent_smoke.py against a local fake OpenAI SSE server."""

import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import agent_smoke as asm  # noqa: E402


def _start_fake_server(handler_fn):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            events = handler_fn(req)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for evt in events:
                self.wfile.write(f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_port}/v1"


def test_agent_smoke_happy_path():
    seen_prefixes = set()

    def handle(req):
        msgs = req["messages"]
        sys_text = msgs[0]["content"] if msgs and msgs[0]["role"] == "system" else ""
        last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        has_tool_result = any(m["role"] == "tool" for m in msgs)

        if has_tool_result:
            return [
                {"choices": [{"delta": {"reasoning_content": "Pod is running at 87%."}}]},
                {"choices": [{"delta": {"content": "pod_abc123 is RUNNING at 87% GPU util."}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 12}},
            ]
        if "pod_alpha" in last_user and "pod_beta" in last_user:
            return [
                {"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": "c1", "type": "function", "function": {"name": "get_pod_status", "arguments": '{"pod_id": "pod_alpha"}'}},
                    {"index": 1, "id": "c2", "type": "function", "function": {"name": "get_pod_status", "arguments": '{"pod_id": "pod_beta"}'}},
                ]}, "finish_reason": "tool_calls"}]},
                {"choices": [], "usage": {"prompt_tokens": 200, "completion_tokens": 24}},
            ]
        if "pod_abc123" in last_user:
            return [
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c0", "type": "function", "function": {"name": "get_pod_status", "arguments": '{"pod_id": '}}]}}]},
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"pod_abc123"}'}}]}, "finish_reason": "tool_calls"}]},
                {"choices": [], "usage": {"prompt_tokens": 150, "completion_tokens": 10}},
            ]
        if "service_00" in last_user:
            hit = sys_text in seen_prefixes
            seen_prefixes.add(sys_text)
            return [
                {"choices": [{"delta": {"content": "US-TX-2"}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 3100, "completion_tokens": 4,
                                          "prompt_tokens_details": {"cached_tokens": 3000 if hit else 0}}},
            ]
        return [
            {"choices": [{"delta": {"content": "READY"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 2}},
        ]

    srv, url = _start_fake_server(handle)
    try:
        res = asm.run_suite(url, "", "test-model", prefix_tokens=1024)
    finally:
        srv.shutdown()

    assert res["passed"] is True
    caps = res["capabilities"]
    assert caps["streaming_ok"] is True
    assert caps["supports_function_calling"] is True
    assert caps["supports_parallel_function_calling"] is True
    assert caps["supports_reasoning"] is True
    assert caps["supports_prompt_caching"] is True
    assert caps["raw_tag_leak"] is False
    assert caps["prefix_cache_hit_ratio"] > 0.9


def test_agent_smoke_catches_raw_tool_leak_and_cache_miss():
    def handle(req):
        msgs = req["messages"]
        last_user = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
        if "pod_abc123" in last_user:
            # Simulates broken --tool-call-parser leaking raw tags in content.
            return [
                {"choices": [{"delta": {"content": '<tool_call>{"name":"get_pod_status"}</tool_call>'}, "finish_reason": "stop"}]},
                {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10}},
            ]
        return [
            {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 1500, "completion_tokens": 2,
                                      "prompt_tokens_details": {"cached_tokens": 0}}},
        ]

    srv, url = _start_fake_server(handle)
    try:
        res = asm.run_suite(url, "", "broken-model", prefix_tokens=512)
    finally:
        srv.shutdown()

    assert res["passed"] is False
    assert res["probes"]["single_tool_call"]["raw_tag_leak"] is True
    assert res["probes"]["prefix_cache_hit"]["passed"] is False
    assert "cached_tokens=0" in res["probes"]["prefix_cache_hit"]["hint"]
