# Agent Inference Reference Stack (Runpod + LiteLLM + Prefix Routing + LMCache)

Reference deployment topology for the Runpod agent stack:

```text
[MCP / Tools / Agents]
        │  (OpenAI / Anthropic SDK, X-Tenant-Id, X-Session-Id)
        ▼
[LiteLLM Gateway]          <── Jeremy owns: auth, budgets, fallbacks, model aliases
        │  (one logical endpoint per model pool)
        ▼
[Prefix-Aware Router]      <── You own: KV cache affinity, tenant isolation, load-skew guard
   (prefix_router.py or sgl-router / llm-d)
        │
   ┌────┴────┐
   ▼         ▼
[Worker 1] [Worker 2]      <── vLLM / SGLang + FP8/NVFP4 + FP8 KV + LMCache (Host DRAM offload)
```

## Files

| File | Purpose |
|---|---|
| `litellm_config.yaml` | Drop-in LiteLLM gateway config pointing at the prefix-aware router + cloud fallback + cached-token pricing |
| `lmcache-config.yaml` | LMCache Host DRAM (+ optional local NVMe) KV offload config so agent prefixes survive 30 s–5 min MCP tool pauses |
| `docker-compose.yml` | Local/multi-GPU reference stack wiring LiteLLM → Prefix Router → 2× vLLM replicas |
| `runpod_serve_recipes.sh` | Tuned `vllm serve` / SGLang commands for B200 NVFP4, H200 FP8+LMCache, 8×H200/B200 MoE (DP+EP), and NIXL P/D disagg |

## Team Seam Contracts

### 1. Gateway Seam (LiteLLM ↔ Inference)
* LiteLLM points each self-hosted model alias at **one** prefix-aware router URL (never raw round-robin across replicas).
* Forward `X-Tenant-Id` (or per-tenant virtual key hash) and `X-Session-Id` so prefix routing preserves tenant isolation.
* Emit accurate `usage.prompt_tokens_details.cached_tokens` so LiteLLM tracks cached-token discounts cleanly.
* Expose `/health` (503 when saturated/unhealthy) so LiteLLM fails over to fallback providers cleanly instead of queueing into a melted replica.

### 2. MCP / Agent Harness Seam
* Keep the **system prompt + deterministically sorted MCP tool definitions** strictly static at the front of `messages`. Never inject per-turn timestamps or changing session metadata at the top of the system prompt—use `bench/agent_bench.py --prefix-drift` to quantify the exact TTFT/cost penalty if this regresses.
* Gate every new model or quantization with `pipeline/agent_smoke.py` + `bench/agent_eval.py` before adding it to `litellm_config.yaml`.
