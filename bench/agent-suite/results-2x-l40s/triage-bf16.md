## vLLM Profile Triage: `vllm-bf16.log`

### Active Kernels & Execution
- **Attention:** FLASH_ATTN
- **Linear / Quant:** default BF16/cuBLAS
- **MoE:** none / dense
- **Linear-Attn / SSM:** none
- **torch.compile:** ON (26.75 s)
- **CUDA graphs:** PIECEWISE, FULL

### Memory & Runtime Telemetry
- **Weights:** 15.27 GiB (loaded in 7.11 s) | **KV pool:** 23.32 GiB (164864 tokens)
- **Peak throughput:** prompt 1947 tok/s | gen 46 tok/s
- **Peak load:** running=1, waiting=0, KV usage=8.5%, last prefix hit=24.5%

### Findings

### Next-Step Profiling Commands
- `nsys`: `nsys profile -o vllm_step --trace=cuda,nvtx,osrt --cuda-graph-trace=node --capture-range=cudaProfilerApi --stop-on-exit=true <serve_or_bench_cmd>`
- `ncu`: `ncu --set full --import-source on -k 'regex:.*(flash|trtllm|moe|gemm|cutlass|gdn).*' --launch-skip 20 --launch-count 10 -o kernel_roofline <python_step_script>`
