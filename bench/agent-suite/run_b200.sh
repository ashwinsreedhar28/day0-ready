#!/usr/bin/env bash
# 1x B200/H200 Frontier Hybrid-MoE Agent Suite (Qwen/Qwen3.6-35B-A3B):
#   - CPU check (hybrid GDN KV profile + tool template)
#   - Tuned vLLM serve: FP8 KV cache + 32K chunked-prefill budget + prefix caching
#   - 5-probe agent_smoke.py (verifies hybrid linear-attn Mamba 'align' prefix caching!)
#   - 12-case agent_eval.py at 16K context (FP8 KV long-context recall + tool calling)
#   - Multi-turn agent_bench.py (stable vs prefix-drift) + /metrics + profile_triage + LiteLLM YAML
set -euo pipefail

MODEL="${MODEL:-Qwen/Qwen3.6-35B-A3B}"
POD_RATE="${POD_RATE:-8.99}"
OUT="${OUT:-/root/out-b200}"
P1=9001
mkdir -p "$OUT"

export HF_XET_HIGH_PERFORMANCE=1
pkill -f "vllm serve" 2>/dev/null || true
sleep 2

wait_health() {
  local port="$1"
  local pid="$2"
  local logf="$3"
  for i in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null; then
      echo "[ready] port $port up after $((i*3))s"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "[error] server on port $port died; tail:"
      tail -n 80 "$logf"
      return 1
    fi
    sleep 3
  done
  echo "[error] timed out waiting for port $port"
  tail -n 80 "$logf"
  return 1
}

scrape_prefix_metrics() {
  local tag="$1"
  python3 - "$tag" "$P1" "$OUT" <<'PY'
import json, re, sys, urllib.request
from pathlib import Path
tag, p1, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
txt = urllib.request.urlopen(f"http://127.0.0.1:{p1}/metrics", timeout=10).read().decode()
hits = sum(float(m.group(1)) for m in re.finditer(r'^vllm:prefix_cache_hits_total\{[^}]*\}\s+([0-9.eE+-]+)', txt, re.M))
queries = sum(float(m.group(1)) for m in re.finditer(r'^vllm:prefix_cache_queries_total\{[^}]*\}\s+([0-9.eE+-]+)', txt, re.M))
snap = {"hits_tokens": hits, "queries_tokens": queries}
(out / f"vllm-metrics-{tag}.json").write_text(json.dumps(snap, indent=2) + "\n")
print(f"[metrics {tag}]", json.dumps(snap))
PY
}

echo "=== GPU & vLLM info ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | tee "$OUT/gpus.txt"
python3 -c "import vllm, torch; print('vllm:', vllm.__version__, 'torch:', torch.__version__)" | tee "$OUT/versions.txt"

echo "=== Step 1: CPU readiness check (KV profile + tool template + parsers) ==="
if [ ! -s "$OUT/cpu-check.json" ]; then
  python3 /root/day0/checks/cpu_check.py "$MODEL" > "$OUT/cpu-check.json" || true
fi

# Pick best available tool parser for Qwen3.6 (qwen3_coder, qwen3_xml, or hermes)
TOOL_PARSER=$(python3 - <<'PY'
avail = set()
for mod in ("vllm.tool_parsers", "vllm.entrypoints.openai.tool_parsers"):
    try:
        m = __import__(mod, fromlist=["ToolParserManager"])
        avail = set(m.ToolParserManager.list_registered())
        break
    except Exception:
        pass
for cand in ("qwen3_coder", "qwen3_xml", "hermes"):
    if cand in avail:
        print(cand)
        break
else:
    print("hermes")
PY
)
echo "Selected tool-call-parser: $TOOL_PARSER"

echo "=== Step 2: Serve $MODEL with FP8 KV + 32K chunked prefill budget ==="
rm -f "$OUT/vllm-qwen36-fp8kv.log" "$OUT/vllm-qwen36-bf16kv.log"
vllm serve "$MODEL" \
  --served-model-name qwen3.6-35b-a3b \
  --host 127.0.0.1 --port "$P1" \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --kv-cache-dtype fp8 \
  --max-model-len 36864 \
  --max-num-batched-tokens 32768 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser "$TOOL_PARSER" \
  --reasoning-parser qwen3 \
  > "$OUT/vllm-qwen36-fp8kv.log" 2>&1 &
PID_V=$!

if ! wait_health "$P1" "$PID_V" "$OUT/vllm-qwen36-fp8kv.log"; then
  kill "$PID_V" 2>/dev/null || true; wait "$PID_V" 2>/dev/null || true
  pkill -f "vllm serve" 2>/dev/null || true; sleep 3
  echo "Retrying without --kv-cache-dtype fp8 in case hybrid GDN rejects fp8 KV..."
  vllm serve "$MODEL" \
    --served-model-name qwen3.6-35b-a3b \
    --host 127.0.0.1 --port "$P1" \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --max-model-len 36864 \
    --max-num-batched-tokens 32768 \
    --gpu-memory-utilization 0.88 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser "$TOOL_PARSER" \
    --reasoning-parser qwen3 \
    > "$OUT/vllm-qwen36-bf16kv.log" 2>&1 &
  PID_V=$!
  wait_health "$P1" "$PID_V" "$OUT/vllm-qwen36-bf16kv.log"
fi

echo "=== Step 3: 5-Probe Agent Smoke ==="
python3 /root/day0/pipeline/agent_smoke.py \
  --base-url "http://127.0.0.1:${P1}/v1" --model qwen3.6-35b-a3b \
  --out "$OUT/smoke-qwen36.json" || true

echo "=== Step 4: 12-Case Agentic Eval @ 16K Context ==="
python3 /root/day0/bench/agent_eval.py \
  --base-url "http://127.0.0.1:${P1}/v1" --model qwen3.6-35b-a3b \
  --context-tokens 16384 \
  --out "$OUT/eval-qwen36-16k.json" || true

echo "=== Step 5a: Multi-Turn Agent Benchmark (16 sessions x 5 turns x 8K prefix, STABLE) ==="
scrape_prefix_metrics "before-stable"
python3 /root/day0/bench/agent_bench.py \
  --base-url "http://127.0.0.1:${P1}/v1" --model qwen3.6-35b-a3b \
  --sessions 16 --turns 5 --prefix-tokens 8192 --prefix-salt b200stable --turn-input-tokens 512 --max-tokens 256 \
  --stagger-ms 80 --slo-ttft-ms 1000 --slo-tpot-ms 15 \
  --gpu-hourly-usd "$POD_RATE" \
  --out "$OUT/bench-qwen36-stable.json"
scrape_prefix_metrics "after-stable"

echo "=== Step 5b: Multi-Turn Agent Benchmark (16 sessions x 5 turns x 8K prefix, PREFIX DRIFT) ==="
scrape_prefix_metrics "before-drift"
python3 /root/day0/bench/agent_bench.py \
  --base-url "http://127.0.0.1:${P1}/v1" --model qwen3.6-35b-a3b \
  --sessions 16 --turns 5 --prefix-tokens 8192 --prefix-salt b200drift --turn-input-tokens 512 --max-tokens 256 \
  --prefix-drift --stagger-ms 80 --slo-ttft-ms 1000 --slo-tpot-ms 15 \
  --gpu-hourly-usd "$POD_RATE" \
  --out "$OUT/bench-qwen36-drift.json"
scrape_prefix_metrics "after-drift"

echo "=== Step 6: Triage Log + Generate LiteLLM YAML ==="
LOGF="$OUT/vllm-qwen36-fp8kv.log"
[ -f "$OUT/vllm-qwen36-bf16kv.log" ] && LOGF="$OUT/vllm-qwen36-bf16kv.log"
python3 /root/day0/bench/profile_triage.py "$LOGF" > "$OUT/triage-qwen36.md"
python3 /root/day0/pipeline/litellm_spec.py \
  --model "$MODEL" --served-model qwen3.6-35b-a3b \
  --api-base "http://prefix-router:9080/v1" \
  --max-input-tokens 36864 \
  --smoke-json "$OUT/smoke-qwen36.json" \
  --bench-json "$OUT/bench-qwen36-stable.json" \
  --yaml > "$OUT/litellm-qwen36.yaml"

kill "$PID_V" || true
wait "$PID_V" 2>/dev/null || true
echo "ALL_DONE_B200"
