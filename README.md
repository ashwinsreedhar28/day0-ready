# day0-ready

Goal: when an open-weight model drops, a tested Runpod Serverless vLLM worker for it exists within hours, not weeks.

`study/` measures the gap today. In a hand-picked sample of 25 new-architecture releases in 2026, the median wait from public weights to a published `runpod/worker-v1-vllm` image whose vLLM lists the architecture is **24 days** (over the 23 with a vLLM final release; a registry proxy that can overstate the real serving delay). vLLM itself usually publishes a model-named image (`vllm/vllm-openai:gemma4`, `step-5-preview`, ...) on release day: 16 of the 18 such images were available on or before the recorded release date. The worker can't build from those images today because of a version check, fixed in [ashwinsreedhar28/worker-vllm `fix/version-guard-any-base-tag`](https://github.com/ashwinsreedhar28/worker-vllm/tree/fix/version-guard-any-base-tag).

First launch through the pipeline: [RecursiveSI/flint](https://huggingface.co/RecursiveSI/flint) (repo created 2026-10-21 14:21 UTC). vLLM pushed `vllm/vllm-openai:flint` at 16:09, the worker image built from it was pushed at 20:05, and it answered a chat request on a Runpod Serverless B200 at 21:33 the same day, with one model-specific setting (`ATTENTION_BACKEND=FLASHINFER`). It can't run on an H200 in vLLM: its BF16 MoE needs a Blackwell-only kernel ([result and logs](data/smoke/day0-flint-b779895.json)). The detector wasn't live when flint launched, so this isn't a time-to-ready measurement yet.

## Pipeline

| stage | what | GPU | status |
|---|---|---|---|
| detect | every 30 min: new model-named `vllm/vllm-openai` tags, matched to a Hugging Face repo (24-lab watchlist, then HF search) | no | `.github/workflows/detect.yml`, `detect/poll.py`; starts a build per new launch |
| build | worker-vllm `FROM vllm/vllm-openai:<day-0 tag>`, pushed to `ghcr.io` | no | `.github/workflows/build-day0.yml` |
| CPU checks | inside the built image: architecture resolution, transformers config, vLLM `ModelConfig`, tokenizer | no | `checks/cpu_check.py`, run by the build |
| smoke test | one request on a Serverless endpoint, GPU class picked from the weight size; on failure: `GPU_MEMORY_UTILIZATION=0.85` (first-request OOM), next GPU class (startup OOM, capped by `max_gpu`), `TRUST_REMOTE_CODE=true` only when allowed | yes, capped | `.github/workflows/smoke.yml` (`pipeline/smoke.py`), started by every dispatched build |
| pre-warm | torch.compile cache on a network volume per (model, GPU) + stale cache pruning | yes | `pipeline/prewarm.py` |
| board | per launch: tag push time, model, build, CPU verdict, smoke test, tag → worker image | no | [`data/board.md`](data/board.md), regenerated on every recorded build |
| deploy recipe | per launch whose own model passed: the exact template and endpoint request bodies, image digest, GPU class, env | no | [`data/ready.json`](data/ready.json) |

## Run a build

Actions → **Build day-0 worker** → Run workflow, with a `vllm_tag` (e.g. `muse-spark-open`) and the Hugging Face `model` to check. The result lands in the run summary and as `ghcr.io/ashwinsreedhar28/worker-vllm:day0-<tag>`.

## Automatic smoke tests

After a dispatched build pushes an image and its CPU checks resolve the model, `build-day0.yml` starts `smoke.yml` on the pinned image with `gpu=auto, max_gpu=48gb`. Spend limits:

- Classes above 48 GB never start automatically. Run `smoke.yml` by hand with a larger `max_gpu`; those runs use the `gpu-large` environment, which can require an approval.
- `max_minutes` (default 40) across all attempts, one worker per endpoint, endpoints scaled to zero on exit.
- A rolling 24 h budget (`SMOKE_BUDGET_USD` repo variable, default $10) over the recorded runs, using the highest listed Serverless rate in each class.
- A model that needs `TRUST_REMOTE_CODE` stops there; rerun with `allow_remote_code` after reading the repo's code.

Setup: the repo secret `RUNPOD_API_KEY` (a key used only for this), and optionally required reviewers on the `gpu-large` environment.

## Run a smoke test by hand

Needs a Runpod API key (kept out of the repo, e.g. in `~/.runpod.env`). Spend is capped by `--max-minutes` and `--max-gpu`; endpoints are scaled to zero on exit and deleted on a pass.

```
python3 pipeline/smoke.py --env-file ~/.runpod.env \
  --image ghcr.io/ashwinsreedhar28/worker-vllm:day0-<tag>-<sha> --model <org/repo> \
  --gpu 24gb --max-gpu 48gb [--set KEY=VALUE ...]
```

The result goes to `data/smoke/<image tag>.json` and shows up on the board.

## Agent readiness, benchmarking & LiteLLM handoff

Once a model serves an OpenAI-compatible endpoint (Pod, Load Balancer, or LiteLLM proxy), run the 5-probe agent readiness suite (SSE streaming, single & parallel MCP tool calls, raw tag-leak check, multi-turn tool-result + reasoning check, and prefix-cache hit verification):

```
python3 pipeline/agent_smoke.py --base-url http://127.0.0.1:8000/v1 \
  --model RecursiveSI/flint --out data/smoke/agent-flint.json
```

Benchmark realistic multi-turn agent workloads (shared static prefix, growing history, tool-call pauses, cold vs. warm TTFT, prefix hit ratio, SLO goodput, and $/1M token economics; add `--prefix-drift` to measure cache-busting cost):

```
python3 bench/agent_bench.py --base-url http://127.0.0.1:8000/v1 \
  --model RecursiveSI/flint --sessions 16 --turns 6 --prefix-tokens 8192 \
  --tool-pause-s 2.0 --gpu-hourly-usd 7.99 --out bench/results/flint-agent.json
```

Generate a ready-to-paste LiteLLM `model_list` entry (capabilities + cost-per-token estimates) for the gateway:

```
python3 pipeline/litellm_spec.py --model RecursiveSI/flint \
  --api-base https://api.runpod.ai/v2/<ENDPOINT_ID>/openai/v1 \
  --smoke-json data/smoke/agent-flint.json \
  --bench-json bench/results/flint-agent.json --yaml
```

Run the 12-case agentic eval & quantization regression gate (tool calling, multi-turn recovery & injection resistance, 10/50/90% long-context recall, strict JSON; pass `--baseline` to gate FP8/NVFP4/FP8-KV against BF16):

```
python3 bench/agent_eval.py --base-url http://127.0.0.1:8000/v1 \
  --model RecursiveSI/flint --context-tokens 16384 \
  --baseline bench/results/eval-flint-bf16.json --max-drop-pct 5.0
```

Triage any vLLM server log for active kernels, `torch.compile`/CUDA-graph fallbacks, KV vs. prefill-budget bottlenecks, and ready-to-run `nsys`/`ncu` commands:

```
python3 bench/profile_triage.py bench/flint-b200/serve-nvfp4.log
```

Pre-warm vLLM `torch.compile` caches on a Runpod Network Volume (and prune stale versioned caches):

```
python3 pipeline/prewarm.py prune --cache-root /runpod-volume/vllm-cache --keep-latest 2 --dry-run
python3 pipeline/prewarm.py warm --image ghcr.io/ashwinsreedhar28/worker-vllm:day0-flint \
  --model RecursiveSI/flint --gpu-type "NVIDIA B200" --volume-id <VOL_ID> --dry-run
```

Multi-replica serving behind LiteLLM: run `pipeline/prefix_router.py` (tenant-isolated chained-block prefix routing + load-skew guard + Prometheus `/metrics`) and see [`deploy/agent-stack/`](deploy/agent-stack/README.md) for LiteLLM, LMCache, Docker Compose, and Runpod B200/H200/8×MoE/P-D disaggregation recipes.
