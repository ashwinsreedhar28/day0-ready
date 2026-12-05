#!/usr/bin/env bash
# Tuned Runpod serving recipes for agentic workloads across 4 common topologies.
# Inspect and adapt flags (parsers, quantization, GPU count) to each model's cpu_check.py output.
set -euo pipefail

MODE="${1:-help}"

case "$MODE" in
  b200-nvfp4)
    # 1x B200: fast subagent / coding model (NVFP4 + FP8 KV + larger prefill budget for 32K contexts)
    exec vllm serve "${MODEL:?set MODEL}" \
      --served-model-name "${SERVED_MODEL:-agent-fast}" \
      --attention-backend FLASHINFER \
      --kv-cache-dtype fp8 \
      --max-model-len "${MAX_MODEL_LEN:-65536}" \
      --max-num-batched-tokens 32768 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser "${TOOL_CALL_PARSER:-hermes}" \
      --host 0.0.0.0 --port 8000
    ;;

  h200-lmcache)
    # 1x H200: FP8 + LMCache Host DRAM KV offloading for long MCP tool-call idle gaps
    export LMCACHE_CONFIG_FILE="${LMCACHE_CONFIG_FILE:-$(dirname "$0")/lmcache-config.yaml}"
    exec vllm serve "${MODEL:?set MODEL}" \
      --served-model-name "${SERVED_MODEL:-agent-h200}" \
      --kv-cache-dtype fp8 \
      --max-model-len "${MAX_MODEL_LEN:-131072}" \
      --enable-prefix-caching \
      --kv-transfer-config '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}' \
      --enable-auto-tool-choice \
      --tool-call-parser "${TOOL_CALL_PARSER:-hermes}" \
      --reasoning-parser "${REASONING_PARSER:-qwen3}" \
      --host 0.0.0.0 --port 8000
    ;;

  moe-8gpu-ep)
    # 8x H200/B200: Frontier sparse MoE (DeepSeek / Qwen-MoE / Kimi class) using DP-Attn + Expert Parallelism + MTP
    exec vllm serve "${MODEL:?set MODEL}" \
      --served-model-name "${SERVED_MODEL:-agent-frontier}" \
      --data-parallel-size 8 \
      --enable-expert-parallel \
      --kv-cache-dtype fp8 \
      --max-model-len "${MAX_MODEL_LEN:-131072}" \
      --enable-prefix-caching \
      --speculative-config '{"method":"mtp","num_speculative_tokens":1}' \
      --enable-auto-tool-choice \
      --tool-call-parser "${TOOL_CALL_PARSER:-deepseek_v3}" \
      --reasoning-parser "${REASONING_PARSER:-deepseek_r1}" \
      --host 0.0.0.0 --port 8000
    ;;

  pd-disagg-prefill)
    # Prefill pool node (NIXL KV producer) for 32K-128K agent contexts where prefill starves decode
    exec vllm serve "${MODEL:?set MODEL}" \
      --served-model-name "${SERVED_MODEL:-agent-pd}" \
      --kv-cache-dtype fp8 \
      --max-model-len "${MAX_MODEL_LEN:-131072}" \
      --enable-prefix-caching \
      --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' \
      --host 0.0.0.0 --port 8100
    ;;

  pd-disagg-decode)
    # Decode pool node (NIXL KV consumer) protecting strict TPOT SLOs
    exec vllm serve "${MODEL:?set MODEL}" \
      --served-model-name "${SERVED_MODEL:-agent-pd}" \
      --kv-cache-dtype fp8 \
      --max-model-len "${MAX_MODEL_LEN:-131072}" \
      --enable-prefix-caching \
      --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}' \
      --host 0.0.0.0 --port 8200
    ;;

  *)
    echo "Usage: MODEL=<org/repo> $0 {b200-nvfp4|h200-lmcache|moe-8gpu-ep|pd-disagg-prefill|pd-disagg-decode}"
    exit 1
    ;;
esac
