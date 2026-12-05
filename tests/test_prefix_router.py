"""End-to-end tests for pipeline/prefix_router.py (affinity, skew guard, tenant isolation, failover, SSE)."""

import http.client
import http.server
import json
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import agent_smoke as asm  # noqa: E402
import prefix_router as pr  # noqa: E402


def _start_backend(name, fail_503=False):
    seen_prefixes = set()
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            if fail_503:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"overloaded")
                return

            sys_text = req["messages"][0]["content"]
            with lock:
                hit = sys_text in seen_prefixes
                seen_prefixes.add(sys_text)
            cached = 1000 if hit else 0

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                evt1 = {"choices": [{"delta": {"content": f"from-{name}"}, "finish_reason": "stop"}]}
                evt2 = {"choices": [], "usage": {"prompt_tokens": 1100, "completion_tokens": 3,
                                                 "prompt_tokens_details": {"cached_tokens": cached}}}
                self.wfile.write(f"data: {json.dumps(evt1)}\n\n".encode("utf-8"))
                self.wfile.write(f"data: {json.dumps(evt2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                body = json.dumps({
                    "choices": [{"message": {"content": f"from-{name}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1100, "completion_tokens": 3,
                              "prompt_tokens_details": {"cached_tokens": cached}},
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}"


def test_tenant_isolation_and_load_skew_guard():
    router = pr.PrefixRouter(["http://w1:8000", "http://w2:8000"], max_skew=2, strategy="prefix")
    sys_prompt = "A" * 1024
    payload = {"model": "m", "messages": [{"role": "system", "content": sys_prompt}, {"role": "user", "content": "hi"}]}

    h_tenant_a = pr.extract_prefix_hashes(payload, tenant_scope="tenant:A")
    h_tenant_b = pr.extract_prefix_hashes(payload, tenant_scope="tenant:B")
    assert h_tenant_a != h_tenant_b  # strict tenant namespace isolation

    # Tenant A turn 1 lands on w1; turn 2 with same prefix hits w1.
    b1, dec1, _ = router.acquire(h_tenant_a)
    assert b1["idx"] == 0 and dec1 == "least_loaded"
    router.release(0, ok=True)

    b2, dec2, hits2 = router.acquire(h_tenant_a)
    assert b2["idx"] == 0 and dec2 == "prefix_hit" and hits2 > 0
    router.release(0, ok=True)

    # Tenant B with identical prompt text must NOT get a prefix hit from Tenant A's cache.
    b_other, dec_other, hits_other = router.acquire(h_tenant_b)
    assert dec_other != "prefix_hit" and hits_other == 0
    router.release(b_other["idx"], ok=True)

    # Load-skew guard: overload w1 (3 inflight vs w2's 0 > max_skew=2) -> redirects to w2.
    router.backends[0]["inflight"] = 3
    router.backends[1]["inflight"] = 0
    b_skew, dec_skew, _ = router.acquire(h_tenant_a)
    assert b_skew["idx"] == 1 and dec_skew == "skew_redirect"
    router.release(1, ok=True)


def test_prefix_router_live_sse_affinity_and_failover():
    b1_srv, b1_url = _start_backend("w1")
    b2_srv, b2_url = _start_backend("w2")
    router = pr.PrefixRouter([b1_url, b2_url], max_skew=4, strategy="prefix")
    r_srv = pr.make_server("127.0.0.1", 0, router)
    threading.Thread(target=r_srv.serve_forever, daemon=True).start()
    r_url = f"http://127.0.0.1:{r_srv.server_port}/v1"

    try:
        prefix = asm.build_static_agent_prefix(1024)
        turn1 = asm.chat_request(r_url, "key-tenant-1", {
            "model": "m", "messages": [{"role": "system", "content": prefix}, {"role": "user", "content": "q1"}],
        }, stream=True)
        turn2 = asm.chat_request(r_url, "key-tenant-1", {
            "model": "m", "messages": [{"role": "system", "content": prefix}, {"role": "user", "content": "q2"}],
        }, stream=True)
        assert turn1["ok"] and turn2["ok"]
        # Both turns routed to the same replica -> Turn 2 got a real backend KV cache hit!
        assert turn1["content"] == turn2["content"]
        assert asm._extract_cached_tokens(turn2["usage"]) == 1000

        # Verify /metrics endpoint exposes Prometheus counters.
        conn = http.client.HTTPConnection("127.0.0.1", r_srv.server_port, timeout=10)
        conn.request("GET", "/metrics")
        m_resp = conn.getresponse()
        m_text = m_resp.read().decode("utf-8")
        conn.close()
        assert m_resp.status == 200 and "router_prefix_hits_total 1" in m_text
    finally:
        r_srv.shutdown()
        b1_srv.shutdown()
        b2_srv.shutdown()


def test_prefix_router_fails_over_on_503():
    bad_srv, bad_url = _start_backend("bad", fail_503=True)
    good_srv, good_url = _start_backend("good", fail_503=False)
    router = pr.PrefixRouter([bad_url, good_url], max_skew=4, strategy="prefix")
    r_srv = pr.make_server("127.0.0.1", 0, router)
    threading.Thread(target=r_srv.serve_forever, daemon=True).start()
    r_url = f"http://127.0.0.1:{r_srv.server_port}/v1"

    try:
        res = asm.chat_request(r_url, "", {
            "model": "m", "messages": [{"role": "user", "content": "hello"}],
        }, stream=True)
        assert res["ok"] is True
        assert res["content"] == "from-good"
        assert router.snapshot()["failovers"] == 1
    finally:
        r_srv.shutdown()
        bad_srv.shutdown()
        good_srv.shutdown()
