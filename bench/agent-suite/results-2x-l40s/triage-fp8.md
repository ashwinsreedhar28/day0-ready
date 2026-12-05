## vLLM Profile Triage: `vllm-fp8-r2.log`

### Active Kernels & Execution
- **Attention:** FLASHINFER
- **Linear / Quant:** default BF16/cuBLAS
- **MoE:** none / dense
- **Linear-Attn / SSM:** none
- **torch.compile:** ON (0.41 s)
- **CUDA graphs:** PIECEWISE, FULL

### Memory & Runtime Telemetry
- **Weights:** 9.06 GiB (loaded in 7.77 s) | **KV pool:** 29.98 GiB (416768 tokens)
- **Peak throughput:** prompt 9631 tok/s | gen 238 tok/s
- **Peak load:** running=6, waiting=3, KV usage=20.2%, last prefix hit=45.5%

### Findings
- **[HIGH / scheduler_prefill]** Queueing occurred (peak Waiting=3) while KV cache stayed under 20.2%: bottleneck is prefill compute/chunk budget, not KV capacity. -> *Sweep larger --max-num-batched-tokens (e.g. 32768), maximize prefix-cache hit rate via prefix_router.py, or split P/D pools (NIXL).*

### Next-Step Profiling Commands
- `nsys`: `nsys profile -o vllm_step --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi --stop-on-exit=true <serve_or_bench_cmd>`
- `ncu`: `ncu --set full --import-source on -k 'regex:.*(flash|trtllm|moe|gemm|cutlass|gdn).*' --launch-skip 20 --launch-count 10 -o kernel_roofline <python_step_script>`
