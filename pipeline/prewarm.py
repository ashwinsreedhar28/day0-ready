"""Pre-warm vLLM torch.compile AOT caches on a Runpod Network Volume and prune stale entries.

    # Prune old compile-cache entries on a mounted volume (dry run first):
    python3 pipeline/prewarm.py prune --cache-root /runpod-volume/vllm-cache --keep-latest 2 --max-gb 20 --dry-run

    # Spin up a short-lived Pod mounting a Network Volume to pre-warm weights + compile cache:
    python3 pipeline/prewarm.py warm --image ghcr.io/ashwinsreedhar28/worker-vllm:day0-flint \
        --model RecursiveSI/flint --gpu-type "NVIDIA B200" --volume-id <vol_id> \
        --env-file ~/.runpod.env

Background (from study/README.md): vLLM keys torch.compile caches on VllmConfig.compute_hash(),
which includes vllm.__version__. Without pre-warming, cold starts burn 37-65+ s compiling;
without pruning, every vLLM version upgrade leaks old cache directories on the network volume.
Stdlib only.
"""

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runpod_api as rp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PREWARM_DIR = ROOT / "data" / "prewarm"


def _dir_size_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            p = Path(root) / fn
            try:
                total += p.lstat().st_size
            except OSError:
                pass
    return total


def _dir_mtime(path):
    latest = path.stat().st_mtime
    for root, _dirs, files in os.walk(path):
        for fn in files:
            p = Path(root) / fn
            try:
                mt = p.lstat().st_mtime
                if mt > latest:
                    latest = mt
            except OSError:
                pass
    return latest


def scan_compile_cache(cache_root):
    """Inspect VLLM_CACHE_ROOT/torch_compile_cache (backend + torch_aot_compile entries)."""
    root = Path(cache_root)
    base = root / "torch_compile_cache" if (root / "torch_compile_cache").is_dir() else root
    entries = []
    if not base.is_dir():
        return {"root": str(base), "exists": False, "total_gb": 0.0, "entries": []}

    for child in sorted(base.iterdir()):
        if not child.is_dir():
            continue
        if child.name == "torch_aot_compile":
            for aot_child in sorted(child.iterdir()):
                if aot_child.is_dir():
                    sz = _dir_size_bytes(aot_child)
                    entries.append({
                        "kind": "aot",
                        "name": aot_child.name,
                        "path": str(aot_child),
                        "size_bytes": sz,
                        "size_gb": round(sz / 1e9, 3),
                        "mtime": _dir_mtime(aot_child),
                    })
        else:
            sz = _dir_size_bytes(child)
            entries.append({
                "kind": "backend",
                "name": child.name,
                "path": str(child),
                "size_bytes": sz,
                "size_gb": round(sz / 1e9, 3),
                "mtime": _dir_mtime(child),
            })

    entries.sort(key=lambda e: e["mtime"], reverse=True)
    total_bytes = sum(e["size_bytes"] for e in entries)
    return {
        "root": str(base),
        "exists": True,
        "count": len(entries),
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / 1e9, 3),
        "entries": entries,
    }


def prune_compile_cache(cache_root, keep_latest=2, max_gb=20.0, dry_run=True):
    """Prune stale torch.compile cache dirs, keeping newest `keep_latest` per kind and staying under `max_gb`."""
    inv = scan_compile_cache(cache_root)
    if not inv["exists"]:
        return {**inv, "dry_run": dry_run, "deleted": [], "reclaimed_gb": 0.0}

    max_bytes = int(max_gb * 1e9) if max_gb is not None else None
    kept_by_kind = {"aot": [], "backend": []}
    to_delete = []

    # Entries are sorted newest -> oldest.
    for e in inv["entries"]:
        bucket = kept_by_kind.setdefault(e["kind"], [])
        if len(bucket) < keep_latest:
            bucket.append(e)
        else:
            to_delete.append(e)

    # If the kept set still exceeds max_gb, evict oldest kept entries (always leaving at least 1 newest if any).
    kept = sorted(kept_by_kind["aot"] + kept_by_kind["backend"], key=lambda e: e["mtime"], reverse=True)
    if max_bytes is not None:
        while len(kept) > 1 and sum(e["size_bytes"] for e in kept) > max_bytes:
            to_delete.append(kept.pop())

    reclaimed = 0
    deleted = []
    for e in to_delete:
        if not dry_run:
            shutil.rmtree(e["path"], ignore_errors=True)
        reclaimed += e["size_bytes"]
        deleted.append({"kind": e["kind"], "name": e["name"], "size_gb": e["size_gb"], "path": e["path"]})

    return {
        "root": inv["root"],
        "dry_run": dry_run,
        "before_gb": inv["total_gb"],
        "after_gb": round((inv["total_bytes"] - reclaimed) / 1e9, 3),
        "reclaimed_gb": round(reclaimed / 1e9, 3),
        "kept_count": len(kept),
        "deleted": deleted,
    }


def prewarm_command(model, max_model_len=32768, extra_vllm_args=None, volume_mount="/runpod-volume"):
    """Shell command that downloads weights, boots vLLM, fires 1 warmup request, then exits cleanly."""
    extra = " ".join(extra_vllm_args or [])
    return (
        "set -euo pipefail; "
        f"export HF_HOME={volume_mount}/hf-cache; "
        f"export VLLM_CACHE_ROOT={volume_mount}/vllm-cache; "
        "mkdir -p \"$HF_HOME\" \"$VLLM_CACHE_ROOT\"; "
        f"vllm serve {model} --max-model-len {int(max_model_len)} --host 127.0.0.1 --port 8000 {extra} "
        "> /tmp/prewarm-vllm.log 2>&1 & "
        "VPID=$!; "
        "for i in $(seq 1 180); do "
        "  if curl -sf http://127.0.0.1:8000/health >/dev/null; then break; fi; "
        "  if ! kill -0 $VPID 2>/dev/null; then tail -n 80 /tmp/prewarm-vllm.log; exit 1; fi; "
        "  sleep 5; "
        "done; "
        "curl -sf http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' "
        f"-d '{{\"model\":\"{model}\",\"messages\":[{{\"role\":\"user\",\"content\":\"ok\"}}],\"max_tokens\":4}}' "
        ">/dev/null; "
        "kill $VPID || true; wait $VPID || true; "
        "echo PREWARM_DONE"
    )


def prewarm_pod_body(
    name,
    image,
    model,
    gpu_type,
    volume_id,
    gpu_count=1,
    max_model_len=32768,
    env=None,
    extra_vllm_args=None,
    volume_mount="/runpod-volume",
    container_disk_gb=60,
):
    """Build a Runpod REST POST /v1/pods body for one-shot compile-cache pre-warming."""
    cmd = prewarm_command(model, max_model_len=max_model_len, extra_vllm_args=extra_vllm_args, volume_mount=volume_mount)
    merged_env = {
        "HF_HOME": f"{volume_mount}/hf-cache",
        "VLLM_CACHE_ROOT": f"{volume_mount}/vllm-cache",
        **(env or {}),
    }
    return {
        "name": name[:60],
        "computeType": "GPU",
        "gpuTypeIds": [gpu_type],
        "gpuCount": int(gpu_count),
        "imageName": image,
        "networkVolumeId": volume_id,
        "volumeMountPath": volume_mount,
        "containerDiskInGb": int(container_disk_gb),
        "dockerStartCmd": ["bash", "-lc", cmd],
        "env": merged_env,
    }


def run_prewarm(
    key,
    image,
    model,
    gpu_type,
    volume_id,
    gpu_count=1,
    max_model_len=32768,
    env=None,
    extra_vllm_args=None,
    max_minutes=30,
    dry_run=False,
):
    """Create a temporary Runpod pre-warm pod, wait for completion or timeout, and always terminate it."""
    tag = image.rsplit(":", 1)[-1].replace(".", "")[:24]
    name = f"day0-prewarm-{tag}-{int(time.time())}"
    body = prewarm_pod_body(
        name=name,
        image=image,
        model=model,
        gpu_type=gpu_type,
        volume_id=volume_id,
        gpu_count=gpu_count,
        max_model_len=max_model_len,
        env=env,
        extra_vllm_args=extra_vllm_args,
    )
    receipt = {
        "image": image,
        "model": model,
        "gpu_type": gpu_type,
        "gpu_count": gpu_count,
        "volume_id": volume_id,
        "max_model_len": max_model_len,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pod_body": body,
    }
    if dry_run:
        receipt["outcome"] = "dry_run"
        return receipt

    t0 = time.time()
    deadline = t0 + max_minutes * 60
    st, pod = rp.call("POST", f"{rp.REST}/pods", key, body)
    if not rp.ok(st):
        receipt.update(outcome="error", detail=f"pod create {st}: {pod}")
        return receipt
    pid = pod["id"]
    receipt["pod_id"] = pid
    outcome = "timeout"
    try:
        while time.time() < deadline:
            time.sleep(15)
            gst, cur = rp.call("GET", f"{rp.REST}/pods/{pid}", key)
            if not rp.ok(gst) or not isinstance(cur, dict):
                continue
            status = (cur.get("desiredStatus") or cur.get("status") or "").upper()
            runtime = cur.get("runtime")
            # One-shot container exits when PREWARM_DONE finishes (runtime becomes None or status EXITED).
            if status in ("EXITED", "STOPPED", "TERMINATED") or (time.time() - t0 > 60 and runtime is None and status != "CREATED"):
                outcome = "done"
                break
    finally:
        rp.call("DELETE", f"{rp.REST}/pods/{pid}", key)

    minutes = round((time.time() - t0) / 60, 1)
    receipt.update(
        outcome=outcome,
        minutes=minutes,
        finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return receipt


def main():
    ap = argparse.ArgumentParser(description="Pre-warm and prune vLLM torch.compile caches on Runpod Network Volumes.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prune = sub.add_parser("prune", help="Scan and prune stale torch_compile_cache entries.")
    p_prune.add_argument("--cache-root", required=True)
    p_prune.add_argument("--keep-latest", type=int, default=2)
    p_prune.add_argument("--max-gb", type=float, default=20.0)
    p_prune.add_argument("--dry-run", action="store_true")

    p_warm = sub.add_parser("warm", help="Spin up a one-shot Runpod Pod to pre-warm weights + compile cache.")
    p_warm.add_argument("--image", required=True)
    p_warm.add_argument("--model", required=True)
    p_warm.add_argument("--gpu-type", required=True, help="e.g. 'NVIDIA B200' or 'NVIDIA H200'")
    p_warm.add_argument("--gpu-count", type=int, default=1)
    p_warm.add_argument("--volume-id", required=True)
    p_warm.add_argument("--max-model-len", type=int, default=32768)
    p_warm.add_argument("--max-minutes", type=int, default=30)
    p_warm.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p_warm.add_argument("--vllm-arg", action="append", default=[])
    p_warm.add_argument("--env-file")
    p_warm.add_argument("--dry-run", action="store_true")
    p_warm.add_argument("--out")

    a = ap.parse_args()
    if a.cmd == "prune":
        res = prune_compile_cache(a.cache_root, keep_latest=a.keep_latest, max_gb=a.max_gb, dry_run=a.dry_run)
        print(json.dumps(res, indent=2))
        return 0

    key = None if a.dry_run else rp.load_key(a.env_file)
    env = dict(s.split("=", 1) for s in a.set)
    res = run_prewarm(
        key=key,
        image=a.image,
        model=a.model,
        gpu_type=a.gpu_type,
        volume_id=a.volume_id,
        gpu_count=a.gpu_count,
        max_model_len=a.max_model_len,
        env=env,
        extra_vllm_args=a.vllm_arg,
        max_minutes=a.max_minutes,
        dry_run=a.dry_run,
    )
    text = json.dumps(res, indent=2)
    if a.out:
        out_path = Path(a.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n")
    print(text)
    return 0 if res["outcome"] in ("done", "dry_run") else 1


if __name__ == "__main__":
    sys.exit(main())
