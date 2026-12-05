# Live Agent Inference Proof Runs (2× L40S + 1× B200)

Measured end-to-end on Runpod Secure Cloud pods running **vLLM 0.34.0** (`torch 2.14.0+cu130`) using the `day0-ready` agent toolkit (`checks/cpu_check.py`, `pipeline/agent_smoke.py`, `pipeline/prefix_router.py`, `pipeline/litellm_spec.py`, `bench/agent_eval.py`, `bench/agent_bench.py`, `bench/profile_triage.py`).

All raw JSON scorecards, vLLM server logs, Prometheus `/metrics` snapshots, triage reports, and generated LiteLLM YAMLs live in [`results-2x-l40s/`](results-2x-l40s/) and [`results-b200-qwen36/`](results-b200-qwen36/).

---

## Run 1: 2× NVIDIA L40S (\$2.18/hr) — `Qwen/Qwen3-8B`

### 1A. BF16 vs. FP8 + FP8-KV Quantization & Agent Gate

| Config (1× L40S, 32K ctx) | Weights | KV Pool | 5-Probe Smoke | 12-Case Agent Eval (8K Needle) | Regression vs. BF16 |
|---|---:|---:|---|---:|---:|
| **BF16** (`vllm-bf16.log`) | ~16 GiB | ~22 GiB | **PASS** (6.5× warm TTFT speedup) | **12 / 12 (100.0%)** | baseline |
| **FP8 + FP8 KV** (`vllm-fp8-r2.log`) | **9.06 GiB** | **29.98 GiB** (417K tok) | **PASS** (6.2× warm TTFT speedup) | **12 / 12 (100.0%)** | **0.0% (PASS)** |

All four eval categories (`tool_calling`, `multi_turn` incl. prompt-injection resistance, `long_context` 10/50/90% needle, and `structured_json`) held at **100.0%** under FP8 weights + FP8 KV cache.

### 1B. Multi-Replica Prefix Routing A/B (2× FP8 Replicas Behind `prefix_router.py`)

Workload: **12 concurrent agent sessions × 5 turns** (60 requests/run), each session with a distinct ~6.1K-token workspace prefix (`--unique-session-prefix`) + growing tool-output history, distinct `--prefix-salt` per run (zero cross-run cache leakage), SLO = `TTFT <= 1500 ms, TPOT <= 25 ms`.

| Routing / Harness Mode | GPU Prefix Hit (`vllm /metrics`) | Warm TTFT p50 | TPOT p50 | Output / Total tok/s | **SLO Goodput** | Cost @ \$2.18/hr (\$/1M out) |
|---|---:|---:|---:|---:|---:|---:|
| **Prefix-Aware Router** (`prefix`, `max_skew=4`) | **78.1%** *(30/30 balanced)* | **183.5 ms** | **24.62 ms** | **371.7 / 30,202** | **71.7%** | **\$1.63** |
| **Round-Robin** (`round_robin`, LiteLLM default) | 59.9% | 209.9 ms | 25.27 ms | 314.1 / 25,519 | 43.3% | \$1.93 |
| **Prefix Drift** (dynamic timestamp at top of prompt) | **0.0%** | **1,990.7 ms** *(10.8× slower)* | **45.21 ms** | 206.1 / 16,784 | **0.0%** | **\$2.94** *(1.80× cost)* |

Key takeaways:
* Even on just **2 replicas**, `prefix_router.py` lifted SLO goodput by **+28.4 percentage points (1.66×)** and cut cost per 1M output tokens by **15.5%** while keeping an exact 30/30 replica split (`router-stats-prefix.json`). At 8–16 replicas, round-robin hit rates drop toward $1/N$, widening this gap dramatically.
* A single dynamic field at the top of the system prompt (`--prefix-drift`) wiped out **100% of KV reuse**, collapsed SLO goodput to **0.0%**, and increased cost by **80%**.

---

## Run 2: 1× NVIDIA B200 (\$8.99/hr) — `Qwen/Qwen3.6-35B-A3B` (Hybrid GDN + MoE, FP8 KV)

Tuned serve config: `--kv-cache-dtype fp8`, `--max-model-len 36864`, `--max-num-batched-tokens 32768`, `--enable-prefix-caching`, `--tool-call-parser qwen3_coder`, `--reasoning-parser qwen3`.

* **KV efficiency:** `cpu_check.py` + `profile_triage.py` confirmed 30 linear-attention (Gated DeltaNet) + 10 full-attention layers → **10 KB/tok FP8 KV** (**0.34 GB at 32K**, ~6.8 ms over 50 GB/s RDMA), giving a **5.57M-token KV pool** (up from 3.91M tokens in BF16) with **TRTLLM quantized-query attention**, **FlashInfer GDN prefill**, **TrtLlmBf16ExpertsMonolithic MoE**, and **piecewise + full CUDA graphs** active.
* **16K Agent Eval:** **9 / 12 (75.0%)** — **100% tool calling** (4/4 incl. parallel), **100% 16K needle recall** (3/3 at 10/50/90% depth under FP8 KV), 2/3 multi-turn (100% prompt-injection resistance), and 0/2 strict JSON (see live catch #2 below).

### Multi-Turn Agent Sweep (16 sessions × 5 turns × 8K prefix, 80 requests, SLO = `TTFT <= 1000 ms, TPOT <= 15 ms`)

| Mode | GPU Prefix Hit (`vllm /metrics`) | Cold / Warm TTFT p50 | TPOT p50 / p95 | Output / Total tok/s | **SLO Goodput** | Cost @ \$8.99/hr (\$/1M out) |
|---|---:|---:|---:|---:|---:|---:|
| **Stable Prefix** (hybrid GDN `align` cache) | **89.5%** | **117.6 / 192.1 ms** | **7.01 / 7.29 ms** | **1,959 / 141,202** | **100.0%** | **\$1.27** |
| **Prefix Drift** | **0.0%** | 725.3 / **1,502.3 ms** | 9.25 / 13.33 ms | 1,075 / 77,598 | **38.8%** | **\$2.32** *(1.82× cost)* |

---

## Real Production Catches Surfaced by These Runs

1. **vLLM 0.34.0 omits `usage.prompt_tokens_details.cached_tokens` in SSE streaming:** Even when vLLM `/metrics` proved **78–89.5% GPU prefix cache hits** (and 6.5× warm TTFT speedup on L40S), streaming `usage` chunks omitted `cached_tokens`. Any LiteLLM gateway relying on OpenAI `usage` for cached-token billing/dashboards will read **0%** unless patched or supplemented by engine `/metrics`.
2. **Reasoning-token truncation on `structured_json` for Qwen3.6:** On the B200 run, `Qwen3.6-35B-A3B` spent all 512 `max_tokens` inside reasoning before emitting final `content` on strict-JSON prompts (so `content` came back empty). Production agent gateways should either disable thinking (`enable_thinking: false`) for strict JSON extraction calls or enforce structured outputs (`response_format` / XGrammar) with a higher token budget.
3. **vLLM 0.34.0 moved tool parsers:** `vllm.entrypoints.openai.tool_parsers` moved to `vllm.tool_parsers` (fixed in `checks/cpu_check.py`).
4. **Runpod PyTorch image port `8001` conflict:** Built-in `nginx` binds `8001` and returns HTTP `405` on `POST`; always bind internal vLLM workers to `9001+` and the prefix router to `9080`.
