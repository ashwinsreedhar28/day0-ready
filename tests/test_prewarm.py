"""Tests for pipeline/prewarm.py (compile-cache scanning, LRU pruning, and pod prewarm)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import prewarm  # noqa: E402
import runpod_api as rp  # noqa: E402


def _make_cache_dir(root, rel, size_bytes, mtime):
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    f = d / "blob.bin"
    f.write_bytes(b"x" * size_bytes)
    os.utime(f, (mtime, mtime))
    os.utime(d, (mtime, mtime))
    return d


def test_scan_and_prune_compile_cache(tmp_path):
    cache = tmp_path / "torch_compile_cache"
    d_old_b = _make_cache_dir(cache, "hash_old_b", 5000, 1000)
    d_mid_b = _make_cache_dir(cache, "hash_mid_b", 5000, 2000)
    d_new_b = _make_cache_dir(cache, "hash_new_b", 5000, 3000)
    d_old_a = _make_cache_dir(cache, "torch_aot_compile/aot_old", 6000, 1100)
    d_new_a = _make_cache_dir(cache, "torch_aot_compile/aot_new", 6000, 3100)

    inv = prewarm.scan_compile_cache(tmp_path)
    assert inv["exists"] is True
    assert inv["count"] == 5

    # Dry run keeps everything on disk while reporting what would be deleted.
    dry = prewarm.prune_compile_cache(tmp_path, keep_latest=1, max_gb=10.0, dry_run=True)
    assert len(dry["deleted"]) == 3
    assert d_old_b.exists() and d_old_a.exists()

    # Real prune removes stale entries, keeping newest 1 per kind (backend + aot).
    res = prewarm.prune_compile_cache(tmp_path, keep_latest=1, max_gb=10.0, dry_run=False)
    assert res["kept_count"] == 2
    assert not d_old_b.exists() and not d_mid_b.exists() and not d_old_a.exists()
    assert d_new_b.exists() and d_new_a.exists()


def test_prewarm_dry_run_and_pod_lifecycle(monkeypatch):
    dry = prewarm.run_prewarm(
        key=None, image="ghcr.io/x/w:day0-flint", model="RecursiveSI/flint",
        gpu_type="NVIDIA B200", volume_id="vol_123", dry_run=True,
    )
    assert dry["outcome"] == "dry_run"
    assert dry["pod_body"]["networkVolumeId"] == "vol_123"
    assert "VLLM_CACHE_ROOT=/runpod-volume/vllm-cache" in dry["pod_body"]["dockerStartCmd"][2]

    calls = []

    def fake_call(method, url, key, body=None):
        calls.append((method, url))
        if method == "POST" and url.endswith("/pods"):
            return 201, {"id": "pod_pw1"}
        if method == "GET" and url.endswith("/pods/pod_pw1"):
            return 200, {"id": "pod_pw1", "desiredStatus": "EXITED", "runtime": None}
        if method == "DELETE" and url.endswith("/pods/pod_pw1"):
            return 204, None
        return 500, "unexpected"

    monkeypatch.setattr(rp, "call", fake_call)
    monkeypatch.setattr(prewarm.time, "sleep", lambda s: None)
    res = prewarm.run_prewarm(
        key="k", image="ghcr.io/x/w:day0-flint", model="RecursiveSI/flint",
        gpu_type="NVIDIA B200", volume_id="vol_123", max_minutes=5, dry_run=False,
    )
    assert res["outcome"] == "done" and res["pod_id"] == "pod_pw1"
    assert ("DELETE", f"{rp.REST}/pods/pod_pw1") in calls
