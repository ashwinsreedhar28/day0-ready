## vLLM Profile Triage: `vllm-qwen36-fp8kv.log`

### Active Kernels & Execution
- **Attention:** FLASH_ATTN, FLASHINFER, TRTLLM attention (query is quantized)
- **Linear / Quant:** default BF16/cuBLAS
- **MoE:** FlashInfer TRTLLM Unquantized, TrtLlmBf16ExpertsMonolithic, TRT-LLM fused MoE
- **Linear-Attn / SSM:** FlashInfer GDN prefill kernel
- **torch.compile:** ON
- **CUDA graphs:** PIECEWISE, FULL

### Memory & Runtime Telemetry
- **Weights:** 64.61 GiB (loaded in 15.85 s) | **KV pool:** 87.74 GiB (5567829 tokens)
- **Peak throughput:** prompt 67498 tok/s | gen 1298 tok/s
- **Peak load:** running=16, waiting=6, KV usage=5.2%, last prefix hit=46.9%

### Findings
- **[INFO / prefix_cache]** Hybrid linear-attention model uses Mamba cache mode 'align'. -> *Verify multi-turn prefix cache hits with pipeline/agent_smoke.py (block-aligned static prefixes are required).*
- **[HIGH / scheduler_prefill]** Queueing occurred (peak Waiting=6) while KV cache stayed under 5.2%: bottleneck is prefill compute/chunk budget, not KV capacity. -> *Sweep larger --max-num-batched-tokens (e.g. 32768), maximize prefix-cache hit rate via prefix_router.py, or split P/D pools (NIXL).*

### Next-Step Profiling Commands
- `nsys`: `nsys profile -o vllm_step --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi --stop-on-exit=true <serve_or_bench_cmd>`
- `ncu`: `ncu --set full --import-source on -k 'regex:.*(flash|trtllm|moe|gemm|cutlass|gdn).*' --launch-skip 20 --launch-count 10 -o kernel_roofline <python_step_script>`
