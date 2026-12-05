#!/usr/bin/env bash
# End-to-end 2x GPU Agent Inference Proof Suite:
#   1. BF16 vs FP8+FP8-KV: agent_smoke.py + agent_eval.py regression gate + profile_triage.py
#   2. 2x identical FP8+FP8-KV replicas behind prefix_router.py:
#      round_robin vs prefix-aware vs prefix-drift A/B via agent_bench.py + ground-truth vLLM /metrics
#   3. Auto-generated LiteLLM config YAML from real measured results.
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3-8B}"
POD_RATE="${POD_RATE:-2.18}"
OUT="${OUT:-/root/out}"
P1=9001
P2=9002
PR=9080
mkdir -p "$OUT"

export HF_HUB_ENABLE_HF_TRANSFER=1

# Clean up any leftover processes from prior attempts.
pkill -f "vllm serve" 2>/dev/null || true
pkill -f "prefix_router.py" 2>/dev/null || true
sleep 2

wait_health() {
  local port="$1"
  local pid="$2"
  local logf="$3"
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null; then
      echo "[ready] port $port up after $((i*3))s"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[error] server on port $port died; tail:"
      tail -n 60 "$logf"
      return 1
    fi
    sleep 3
  done
  echo "[error] timed out waiting for port $port"
  tail -n 60 "$logf"
  return 1
}

scrape_prefix_metrics() {
  local tag="$1"
  python3 - "$tag" "$P1" "$P2" "$OUT" <<'PY'
import json, re, sys, urllib.request
from pathlib import Path
tag, p1, p2, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
snap = {}
for p in (p1, p2):
    txt = urllib.request.urlopen(f"http://127.0.0.1:{p}/metrics", timeout=10).read().decode()
    hits = sum(float(m.group(1)) for m in re.finditer(r'^vllm:prefix_cache_hits_total\{[^}]*\}\s+([0-9.eE+-]+)', txt, re.M))
    queries = sum(float(m.group(1)) for m in re.finditer(r'^vllm:prefix_cache_queries_total\{[^}]*\}\s+([0-9.eE+-]+)', txt, re.M))
    snap[str(p)] = {"hits_tokens": hits, "queries_tokens": queries}
(out / f"vllm-metrics-{tag}.json").write_text(json.dumps(snap, indent=2) + "\n")
print(f"[metrics {tag}]", json.dumps(snap))
PY
}

echo "=== GPU & vLLM info ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "$OUT/gpus.txt"
python3 -c "import vllm, torch; print('vllm:', vllm.__version__, 'torch:', torch.__version__)" | tee "$OUT/versions.txt"

echo "=== Stage 1: Launch BF16 (GPU 0 :$P1) and FP8+FP8-KV (GPU 1 :$P2) in parallel ==="
CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
  --served-model-name qwen3-8b \
  --host 127.0.0.1 --port "$P1" \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  > "$OUT/vllm-bf16.log" 2>&1 &
PID_BF16=$!

CUDA_VISIBLE_DEVICES=1 vllm serve "$MODEL" \
  --served-model-name qwen3-8b \
  --host 127.0.0.1 --port "$P2" \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  > "$OUT/vllm-fp8-r2.log" 2>&1 &
PID_FP8_2=$!

wait_health "$P1" "$PID_BF16" "$OUT/vllm-bf16.log"
echo "=== Stage 1a: BF16 Agent Smoke + Eval Baseline ==="
python3 /root/day0/pipeline/agent_smoke.py \
  --base-url "http://127.0.0.1:${P1}/v1" --model qwen3-8b \
  --out "$OUT/smoke-bf16.json" || true

python3 /root/day0/bench/agent_eval.py \
  --base-url "http://127.0.0.1:${P1}/v1" --model qwen3-8b \
  --context-tokens 8192 \
  --out "$OUT/eval-bf16.json" || true

wait_health "$P2" "$PID_FP8_2" "$OUT/vllm-fp8-r2.log"
echo "=== Stage 1b: FP8 + FP8-KV Agent Smoke + Regression Gate vs BF16 ==="
python3 /root/day0/pipeline/agent_smoke.py \
  --base-url "http://127.0.0.1:${P2}/v1" --model qwen3-8b \
  --out "$OUT/smoke-fp8.json" || true

python3 /root/day0/bench/agent_eval.py \
  --base-url "http://127.0.0.1:${P2}/v1" --model qwen3-8b \
  --context-tokens 8192 \
  --baseline "$OUT/eval-bf16.json" --max-drop-pct 10.0 \
  --out "$OUT/eval-fp8.json" || true

echo "=== Stage 2: Swap GPU 0 to FP8+FP8-KV for 2x Identical Replicas ==="
kill "$PID_BF16" || true
wait "$PID_BF16" 2>/dev/null || true

CUDA_VISIBLE_DEVICES=0 vllm serve "$MODEL" \
  --served-model-name qwen3-8b \
  --host 127.0.0.1 --port "$P1" \
  --quantization fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --reasoning-parser qwen3 \
  > "$OUT/vllm-fp8-r1.log" 2>&1 &
PID_FP8_1=$!
wait_health "$P1" "$PID_FP8_1" "$OUT/vllm-fp8-r1.log"

echo "=== Stage 2a: 2x Replica Benchmark — ROUND ROBIN (salt=rr, 6144-tok prefix) ==="
scrape_prefix_metrics "before-rr"
python3 /root/day0/pipeline/prefix_router.py \
  --host 127.0.0.1 --port "$PR" \
  --backends "http://127.0.0.1:${P1},http://127.0.0.1:${P2}" \
  --strategy round_robin > "$OUT/router-rr.log" 2>&1 &
PID_R=$!
sleep 2
python3 /root/day0/bench/agent_bench.py \
  --base-url "http://127.0.0.1:${PR}/v1" --model qwen3-8b \
  --sessions 12 --turns 5 --prefix-tokens 6144 --prefix-salt rr --unique-session-prefix --turn-input-tokens 256 --max-tokens 160 \
  --stagger-ms 100 --slo-ttft-ms 1500 --slo-tpot-ms 25 \
  --gpu-hourly-usd "$POD_RATE" \
  --out "$OUT/bench-2gpu-round-robin.json"
curl -s "http://127.0.0.1:${PR}/stats" > "$OUT/router-stats-rr.json"
scrape_prefix_metrics "after-rr"
kill "$PID_R" || true; wait "$PID_R" 2>/dev/null || true

echo "=== Stage 2b: 2x Replica Benchmark — PREFIX ROUTER (salt=prefix, 6144-tok prefix) ==="
scrape_prefix_metrics "before-prefix"
python3 /root/day0/pipeline/prefix_router.py \
  --host 127.0.0.1 --port "$PR" \
  --backends "http://127.0.0.1:${P1},http://127.0.0.1:${P2}" \
  --strategy prefix --max-skew 4 > "$OUT/router-prefix.log" 2>&1 &
PID_R=$!
sleep 2
python3 /root/day0/bench/agent_bench.py \
  --base-url "http://127.0.0.1:${PR}/v1" --model qwen3-8b \
  --sessions 12 --turns 5 --prefix-tokens 6144 --prefix-salt prefix --unique-session-prefix --turn-input-tokens 256 --max-tokens 160 \
  --stagger-ms 100 --slo-ttft-ms 1500 --slo-tpot-ms 25 \
  --gpu-hourly-usd "$POD_RATE" \
  --out "$OUT/bench-2gpu-prefix-router.json"
curl -s "http://127.0.0.1:${PR}/stats" > "$OUT/router-stats-prefix.json"
scrape_prefix_metrics "after-prefix"

echo "=== Stage 2c: Prefix-Drift Penalty A/B (simulating buggy dynamic system prompt) ==="
scrape_prefix_metrics "before-drift"
python3 /root/day0/bench/agent_bench.py \
  --base-url "http://127.0.0.1:${PR}/v1" --model qwen3-8b \
  --sessions 12 --turns 5 --prefix-tokens 6144 --prefix-salt drift --unique-session-prefix --turn-input-tokens 256 --max-tokens 160 \
  --prefix-drift --stagger-ms 100 --slo-ttft-ms 1500 --slo-tpot-ms 25 \
  --gpu-hourly-usd "$POD_RATE" \
  --out "$OUT/bench-2gpu-prefix-drift.json"
scrape_prefix_metrics "after-drift"
kill "$PID_R" || true; wait "$PID_R" 2>/dev/null || true

echo "=== Stage 3: Triage Logs + Generate LiteLLM YAML ==="
python3 /root/day0/bench/profile_triage.py "$OUT/vllm-bf16.log" > "$OUT/triage-bf16.md"
python3 /root/day0/bench/profile_triage.py "$OUT/vllm-fp8-r2.log" > "$OUT/triage-fp8.md"
python3 /root/day0/pipeline/litellm_spec.py \
  --model "$MODEL" --served-model qwen3-8b \
  --api-base "http://prefix-router:9080/v1" \
  --smoke-json "$OUT/smoke-fp8.json" \
  --bench-json "$OUT/bench-2gpu-prefix-router.json" \
  --yaml > "$OUT/litellm-qwen3-8b-fp8.yaml"

kill "$PID_FP8_1" "$PID_FP8_2" || true
wait "$PID_FP8_1" "$PID_FP8_2" 2>/dev/null || true
echo "ALL_DONE"
