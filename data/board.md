# Day-0 board

Last poll: 2027-01-01T20:27:07Z. Rows: launches vLLM published a model-named image for.

| vLLM day-0 image | pushed (UTC) | model | worker build | CPU checks | GPU smoke test | recommended config | tag → worker image |
|---|---|---|---|---|---|---|---|
| `afmoe2` | 2027-01-01 16:01 | no match | pending |  |  |  |  |
| `cosmos4` | 2027-01-01 14:28 | no match | pending |  |  |  |  |
| `kimi-k31-pro-cu132-bb0604870774` | 2026-12-24 21:38 | no match | pending |  |  |  |  |
| `hy41-flash` | 2026-12-24 04:09 | tencent/Hy4.1-flash | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/51569557055) → `worker-vllm:day0-hy41-flash` | **fallback**: loads via vLLM's Transformers backend |  |  | backfill |
| `glm54` | 2026-12-23 13:28 | zai-org/GLM-5.4 | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/51399255664) → `worker-vllm:day0-glm54` | **native**: vLLM resolves the architecture natively |  |  | backfill |
| `muse-glimmer-15` | 2026-12-19 21:41 | meta-models/Muse-Glimmer-1.5-30B | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/50545046328) → `worker-vllm:day0-muse-glimmer-15` | **native**: vLLM resolves the architecture natively |  |  | 0.5 h |
| `nemotron-3.5-decision-8b` | 2026-12-15 00:28 | qwegnai/Nemotron-3.5-Decision-8B-QWP_8 (HF search, 0 likes) | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/49877057693) → `worker-vllm:day0-nemotron-3.5-decision-8b` | **native**: vLLM resolves the architecture natively |  |  | backfill |
| `ergo-agentx-x86_64-cu130-7db3c47` | 2026-12-13 16:37 | no match | pending |  |  |  |  |
| `zaya` | 2026-12-10 17:01 | Zyphra/ZAYA1.5-8B-Diffusion (HF search, 41 likes) | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/48694128724) → `worker-vllm:day0-zaya` | **native**: vLLM resolves the architecture natively |  |  | backfill |
| `cohere-asr-v2` | 2026-12-05 13:30 | no match | pending |  |  |  |  |
| `ohe-x86_64-cu130` | 2026-12-05 13:28 | no match | pending |  |  |  |  |
| `qwen4` | 2026-12-04 02:02 | Qwen/Qwen4-35B-A3B | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/47310913797) → `worker-vllm:day0-qwen4` | **native**: vLLM resolves the architecture natively |  |  | backfill |
| `amazon-fmr-ergo` | 2026-12-01 18:29 | no match | pending |  |  |  |  |
| `reflection-project-iris` | 2026-11-30 12:15 | no match | pending |  |  |  |  |
| `glm53-arm64-cu135-d6f7e54` | 2026-11-29 03:49 | zai-org/GLM-5.3 | [failure](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/46259008592) | **-** |  |  | backfill |
| `inkling-2-mini` | 2026-11-20 21:35 | thinkingmachines/Inkling-2-Mini | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/44821958636) → `worker-vllm:day0-inkling-2-mini` | **error**: check failed; see run |  |  | 0.2 h |
| `hy4` | 2026-11-20 03:07 | no match | pending |  |  |  |  |
| `hy4-flash-x86_64-cu130` | 2026-11-18 04:07 | tencent/Hy4-flash | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/44235126770) → `worker-vllm:day0-hy4-flash-x86_64-cu130` | **fallback**: loads via vLLM's Transformers backend |  |  | 0.2 h |
| `inkling-2-small` | 2026-11-12 21:13 | thinkingmachines/Inkling-2-Small | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/43312086042) | **error**: check failed; see run |  |  |  |
| `minimax-m31-flash-x86_64-cu134-5e21ce1-mc0.3.14` | 2026-11-11 19:22 | no match | pending |  |  |  |  |
| `minimax-m31-flash-x86_64-cu134-5e21ce1-mc0.3.13.post1` | 2026-11-11 08:30 | no match | pending |  |  |  |  |
| `efa-nightly` | 2026-11-11 07:25 | no match | pending |  |  |  |  |
| `minimax-m31-flash-x86_64-cu134-569fb50-mc0.3.13.post1` | 2026-11-10 10:13 | no match | pending |  |  |  |  |
| `minimax-m31-flash-x86_64-cu134-05caae0-mc0.3.13.post1` | 2026-11-10 01:59 | no match | pending |  |  |  |  |
| `minimax-m31-flash-x86_64-cu134-b022bb7-mc0.3.13.post1` | 2026-11-08 21:35 | no match | pending |  |  |  |  |
| `cu134-arm64-1107-mdev` | 2026-11-07 02:01 | no match | pending |  |  |  |  |
| `cu134-arm64-1105-mdev` | 2026-11-06 10:35 | no match | pending |  |  |  |  |
| `minimax-m31-flash-x86_64-cu134-bc9a3ac-mc0.3.13.post1` | 2026-11-06 01:21 | no match | pending |  |  |  |  |
| `kimi-k31-mc` | 2026-11-05 20:50 | no match | pending |  |  |  |  |
| `credential-check-01a1ab5c-4439-44f1-9310-92e65b0ed47c` | 2026-11-05 11:00 | no match | pending |  |  |  |  |
| `credential-check-01a1ab58-157d-4ac4-9aac-dfea541fcae3` | 2026-11-05 10:55 | no match | pending |  |  |  |  |
| `kimi-k31` | 2026-11-04 15:49 | moonshotai/Kimi-K3.1-Pro | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/41864288153) → `worker-vllm:day0-kimi-k31` | **native**: vLLM resolves the architecture natively |  |  | 0.6 h |
| `mistral-large-4` | 2026-10-29 14:22 | mistralai/Mistral-Large-4-1T-A52B | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/40893342906) → `worker-vllm:day0-mistral-large-4` | **fallback**: loads via vLLM's Transformers backend |  |  | 0.5 h |
| `minimax-m31-flash-x86_64-cu134` | 2026-10-23 01:07 | MiniMaxAI/MiniMax-M3.1-Flash | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/39882185176) → `worker-vllm:day0-minimax-m31-flash-x86_64-cu134` | **native**: vLLM resolves the architecture natively | not run: 224 GB of weights is more than one 180 GB GPU holds |  | 0.3 h |
| `flint` | 2026-10-21 16:09 | RecursiveSI/flint (HF search, 127 likes) | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/39665308085) → `worker-vllm:day0-flint` | **native**: vLLM resolves the architecture natively | pass: flint, 180gb, ATTENTION_BACKEND=FLASHINFER, 13.1 min |  | backfill |
| `reflection-beam` | 2026-10-16 08:16 | no match | pending |  |  |  |  |
| `muse-spark-open` | 2026-10-15 17:17 | meta-models/Muse-Spark-Open-816B-A42B | pending |  |  |  |  |
| `step-5-preview` | 2026-10-15 00:51 | stepfun-ai/Step-5-Preview | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/39718801214) → `worker-vllm:day0-step-5-preview` | **native**: vLLM resolves the architecture natively | image check with a stand-in model (pass: Qwen3-8B, 24gb, defaults, 7.1 min) |  | backfill |
| `v0.32.0` |  | Qwen/Qwen3-8B | [success](https://github.com/ashwinsreedhar28/day0-ready/actions/runs/39665268200) → `worker-vllm:day0-v0.32.0` | **native**: vLLM resolves the architecture natively |  |  |  |
