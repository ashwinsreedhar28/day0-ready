"""Tenant-isolated, prefix-aware OpenAI reverse proxy / router for multi-replica agent serving.

    python3 pipeline/prefix_router.py --port 8080 \
        --backends http://127.0.0.1:8001,http://127.0.0.1:8002 \
        --max-skew 4 --strategy prefix

Sits between Jeremy's LiteLLM gateway and your vLLM/SGLang replicas:
  - Computes chained block hashes over (tenant_id, model, tools, messages) so multi-turn
    agent requests stick to the replica holding their warm KV prefix cache.
  - Enforces strict tenant isolation (X-Tenant-Id or hashed Authorization header) so
    tenants never share prefix-cache routing affinity (prevents TTFT side-channels).
  - Balances cache affinity against load skew (`--max-skew`): diverts to the least-loaded
    healthy replica when the prefix-hot replica's in-flight queue gets too deep.
  - Streams SSE chunks unbuffered, exposes `/health`, `/stats`, and Prometheus `/metrics`,
    and supports `--strategy round_robin` for direct A/B benchmarking with `agent_bench.py`.

Stdlib only.
"""

import argparse
import hashlib
import http.client
import http.server
import json
import ssl
import sys
import threading
import time
import urllib.parse
from collections import OrderedDict


def _hash_block(prev_digest, chunk_bytes):
    h = hashlib.blake2b(digest_size=16)
    h.update(prev_digest)
    h.update(chunk_bytes)
    return h.digest()


def extract_prefix_hashes(payload, tenant_scope="default", block_chars=256):
    """Compute chained block hashes over canonical (tenant, model, tools, messages) prefix."""
    model = str(payload.get("model") or "")
    seed = hashlib.blake2b(f"{tenant_scope}\x00{model}".encode("utf-8"), digest_size=16).digest()

    parts = []
    if payload.get("tools"):
        parts.append(json.dumps(payload["tools"], sort_keys=True, separators=(",", ":")))
    if isinstance(payload.get("messages"), list):
        for m in payload["messages"]:
            role = m.get("role") or ""
            content = m.get("content")
            if isinstance(content, str):
                text = content
            else:
                text = json.dumps(content, sort_keys=True, separators=(",", ":"))
            parts.append(f"{role}:{text}")
            if m.get("tool_calls"):
                parts.append(json.dumps(m["tool_calls"], sort_keys=True, separators=(",", ":")))
    elif isinstance(payload.get("prompt"), str):
        parts.append(payload["prompt"])

    canonical = "\n".join(parts)
    if not canonical:
        return []

    hashes = []
    prev = seed
    for i in range(0, len(canonical), block_chars):
        chunk = canonical[i:i + block_chars].encode("utf-8")
        # Only hash full blocks (plus block 0 if short) so trailing partial turns match prior prefix blocks cleanly.
        if len(canonical) - i < block_chars and i > 0:
            break
        prev = _hash_block(prev, chunk)
        hashes.append(prev)
    return hashes


def tenant_scope_from_headers(headers):
    """Derive a tenant cache namespace from X-Tenant-Id or hashed Authorization header."""
    tid = headers.get("X-Tenant-Id") or headers.get("x-tenant-id")
    if tid:
        return f"tenant:{tid.strip()}"
    auth = headers.get("Authorization") or headers.get("authorization")
    if auth:
        digest = hashlib.sha256(auth.strip().encode("utf-8")).hexdigest()[:16]
        return f"auth:{digest}"
    return "default"


class PrefixRouter:
    """Thread-safe prefix-aware + load-skew-bounded replica selector."""

    def __init__(self, backends, max_skew=4, strategy="prefix", max_blocks=200_000, unhealthy_cooldown_s=15.0):
        if not backends:
            raise ValueError("at least one backend URL is required")
        self.max_skew = max(0, int(max_skew))
        self.strategy = strategy
        self.max_blocks = max_blocks
        self.unhealthy_cooldown_s = unhealthy_cooldown_s

        self._lock = threading.Lock()
        self._rr_cursor = 0
        self._block_map = OrderedDict()  # block_hash -> set[backend_idx]
        self.backends = [
            {
                "idx": i,
                "url": u.rstrip("/"),
                "inflight": 0,
                "requests": 0,
                "errors": 0,
                "unhealthy_until": 0.0,
            }
            for i, u in enumerate(backends)
        ]
        self.stats = {
            "requests_total": 0,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "skew_redirects": 0,
            "failovers": 0,
        }

    def _healthy_indices(self, now, exclude=None):
        excl = exclude or set()
        healthy = [b["idx"] for b in self.backends if b["idx"] not in excl and b["unhealthy_until"] <= now]
        if healthy:
            return healthy
        # If all backends are in cooldown, try any non-excluded backend rather than hard-failing.
        return [b["idx"] for b in self.backends if b["idx"] not in excl]

    def _record_blocks(self, block_hashes, backend_idx):
        for h in block_hashes:
            owners = self._block_map.get(h)
            if owners is None:
                owners = set()
                self._block_map[h] = owners
            else:
                self._block_map.move_to_end(h)
            owners.add(backend_idx)
        while len(self._block_map) > self.max_blocks:
            self._block_map.popitem(last=False)

    def acquire(self, block_hashes, session_id=None, exclude=None):
        """Choose a backend, increment its inflight counter, and return (backend_dict, decision, hit_blocks)."""
        now = time.monotonic()
        with self._lock:
            candidates = self._healthy_indices(now, exclude=exclude)
            if not candidates:
                return None, "no_backend", 0

            self.stats["requests_total"] += 1
            if self.strategy == "round_robin":
                chosen_idx = candidates[self._rr_cursor % len(candidates)]
                self._rr_cursor += 1
                b = self.backends[chosen_idx]
                b["inflight"] += 1
                b["requests"] += 1
                self._record_blocks(block_hashes, chosen_idx)
                return b, "round_robin", 0

            # Compute longest consecutive prefix match per candidate backend.
            match_len = {i: 0 for i in candidates}
            active = set(candidates)
            for h in block_hashes:
                owners = self._block_map.get(h)
                if not owners:
                    break
                self._block_map.move_to_end(h)
                active &= owners
                if not active:
                    break
                for i in active:
                    match_len[i] += 1

            min_inflight = min(self.backends[i]["inflight"] for i in candidates)
            least_loaded = min(candidates, key=lambda i: (self.backends[i]["inflight"], self.backends[i]["requests"], i))

            best_idx = max(candidates, key=lambda i: (match_len[i], -self.backends[i]["inflight"], -i))
            best_hits = match_len[best_idx]

            if best_hits > 0:
                if self.backends[best_idx]["inflight"] - min_inflight > self.max_skew:
                    chosen_idx = least_loaded
                    decision = "skew_redirect"
                    self.stats["skew_redirects"] += 1
                else:
                    chosen_idx = best_idx
                    decision = "prefix_hit"
                    self.stats["prefix_hits"] += 1
            else:
                self.stats["prefix_misses"] += 1
                if session_id:
                    h = int.from_bytes(hashlib.blake2b(session_id.encode("utf-8"), digest_size=4).digest(), "big")
                    sticky_idx = candidates[h % len(candidates)]
                    if self.backends[sticky_idx]["inflight"] - min_inflight <= self.max_skew:
                        chosen_idx = sticky_idx
                        decision = "session_sticky"
                    else:
                        chosen_idx = least_loaded
                        decision = "skew_redirect"
                        self.stats["skew_redirects"] += 1
                else:
                    chosen_idx = least_loaded
                    decision = "least_loaded"

            b = self.backends[chosen_idx]
            b["inflight"] += 1
            b["requests"] += 1
            self._record_blocks(block_hashes, chosen_idx)
            return b, decision, best_hits

    def release(self, backend_idx, ok=True):
        now = time.monotonic()
        with self._lock:
            b = self.backends[backend_idx]
            b["inflight"] = max(0, b["inflight"] - 1)
            if not ok:
                b["errors"] += 1
                b["unhealthy_until"] = now + self.unhealthy_cooldown_s

    def note_failover(self):
        with self._lock:
            self.stats["failovers"] += 1

    def snapshot(self):
        now = time.monotonic()
        with self._lock:
            hits = self.stats["prefix_hits"]
            misses = self.stats["prefix_misses"]
            denom = hits + misses
            return {
                "strategy": self.strategy,
                "max_skew": self.max_skew,
                "tracked_blocks": len(self._block_map),
                "prefix_hit_ratio": round(hits / denom, 3) if denom else 0.0,
                **self.stats,
                "backends": [
                    {
                        "url": b["url"],
                        "healthy": b["unhealthy_until"] <= now,
                        "inflight": b["inflight"],
                        "requests": b["requests"],
                        "errors": b["errors"],
                    }
                    for b in self.backends
                ],
            }

    def prometheus_metrics(self):
        snap = self.snapshot()
        lines = [
            "# TYPE router_requests_total counter",
            f"router_requests_total {snap['requests_total']}",
            "# TYPE router_prefix_hits_total counter",
            f"router_prefix_hits_total {snap['prefix_hits']}",
            "# TYPE router_prefix_misses_total counter",
            f"router_prefix_misses_total {snap['prefix_misses']}",
            "# TYPE router_skew_redirects_total counter",
            f"router_skew_redirects_total {snap['skew_redirects']}",
            "# TYPE router_failovers_total counter",
            f"router_failovers_total {snap['failovers']}",
            "# TYPE router_prefix_hit_ratio gauge",
            f"router_prefix_hit_ratio {snap['prefix_hit_ratio']}",
            "# TYPE router_tracked_blocks gauge",
            f"router_tracked_blocks {snap['tracked_blocks']}",
            "# TYPE router_backend_inflight gauge",
        ]
        for b in snap["backends"]:
            lines.append(f'router_backend_inflight{{backend="{b["url"]}"}} {b["inflight"]}')
        return "\n".join(lines) + "\n"


def _upstream_connect(backend_url, timeout):
    parsed = urllib.parse.urlparse(backend_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname
    port = parsed.port or (443 if scheme == "https" else 80)
    if scheme == "https":
        conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, parsed.path.rstrip("/")


def make_server(host, port, router, block_chars=256, upstream_timeout=180):
    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code, obj):
            raw = json.dumps(obj, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                snap = router.snapshot()
                any_healthy = any(b["healthy"] for b in snap["backends"])
                self._send_json(200 if any_healthy else 503, {"status": "ok" if any_healthy else "degraded", **snap})
                return
            if self.path == "/stats":
                self._send_json(200, router.snapshot())
                return
            if self.path == "/metrics":
                body = router.prometheus_metrics().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._proxy("GET", b"")

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length > 0 else b""
            self._proxy("POST", body)

        def _proxy(self, method, body):
            block_hashes = []
            if method == "POST" and body:
                try:
                    payload = json.loads(body.decode("utf-8"))
                    if isinstance(payload, dict):
                        tenant = tenant_scope_from_headers(self.headers)
                        block_hashes = extract_prefix_hashes(payload, tenant_scope=tenant, block_chars=block_chars)
                except Exception:  # noqa: BLE001
                    pass

            session_id = self.headers.get("X-Session-Id") or self.headers.get("x-session-id")
            tried = set()
            last_err = None

            for attempt in range(len(router.backends)):
                backend, decision, hit_blocks = router.acquire(block_hashes, session_id=session_id, exclude=tried)
                if backend is None:
                    break
                tried.add(backend["idx"])
                conn = None
                ok = False
                try:
                    conn, base_path = _upstream_connect(backend["url"], upstream_timeout)
                    target_path = base_path + self.path
                    fwd_headers = {
                        k: v for k, v in self.headers.items()
                        if k.lower() not in ("host", "connection", "content-length", "transfer-encoding")
                    }
                    fwd_headers["Content-Length"] = str(len(body))
                    conn.request(method, target_path, body=body if body else None, headers=fwd_headers)
                    resp = conn.getresponse()

                    # Fail over on 502/503/504 before writing headers to client.
                    if resp.status in (502, 503, 504) and attempt + 1 < len(router.backends):
                        resp.read()
                        last_err = f"upstream {backend['url']} returned {resp.status}"
                        router.note_failover()
                        continue

                    ok = resp.status < 500
                    ctype = resp.getheader("Content-Type", "application/json")
                    is_sse = "text/event-stream" in ctype.lower()

                    self.send_response(resp.status)
                    self.send_header("Content-Type", ctype)
                    self.send_header("X-Router-Backend", backend["url"])
                    self.send_header("X-Router-Decision", decision)
                    self.send_header("X-Router-Prefix-Hit-Blocks", str(hit_blocks))
                    if is_sse:
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.readline()
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        self.close_connection = True
                    else:
                        data = resp.read()
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    return
                except Exception as e:  # noqa: BLE001
                    last_err = f"{backend['url']}: {type(e).__name__}: {e}"
                    if attempt + 1 < len(router.backends):
                        router.note_failover()
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except Exception:  # noqa: BLE001
                            pass
                    router.release(backend["idx"], ok=ok)

            self._send_json(502, {"error": {"message": f"All backends failed: {last_err}", "type": "router_error"}})

        def log_message(self, *args):
            pass

    return http.server.ThreadingHTTPServer((host, port), ProxyHandler)


def main():
    ap = argparse.ArgumentParser(description="Tenant-isolated prefix-aware router for multi-replica LLM serving.")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--backends", required=True, help="comma-separated backend base URLs, e.g. http://w1:8000,http://w2:8000")
    ap.add_argument("--strategy", choices=("prefix", "round_robin"), default="prefix")
    ap.add_argument("--max-skew", type=int, default=4, help="max inflight lead before redirecting away from hot replica")
    ap.add_argument("--block-chars", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=180)
    a = ap.parse_args()

    backends = [b.strip() for b in a.backends.split(",") if b.strip()]
    router = PrefixRouter(backends, max_skew=a.max_skew, strategy=a.strategy)
    srv = make_server(a.host, a.port, router, block_chars=a.block_chars, upstream_timeout=a.timeout)
    print(f"prefix_router listening on http://{a.host}:{a.port} -> {backends} (strategy={a.strategy}, max_skew={a.max_skew})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
