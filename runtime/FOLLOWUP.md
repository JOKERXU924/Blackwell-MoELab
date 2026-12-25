# Consistent inference and failure recovery

[中文结果](FOLLOWUP.zh-CN.md) · [Evidence](followup/) · [Offline checks](verify_followup.py)

This development branch extends the [original runtime](README.md). Use trusted local snapshots and private directories. Setup and revision requirements from the runtime README still apply. The measured host has two RTX 5090 GPUs, CUDA 12.8, cuBLAS 12.8.4.1 and PyTorch 2.8.0 cu128 (C++11 ABI). The optional consistent executable links ATen from that installation. It owns the forward pass in C++ and calls neither a Python model nor Transformers. A standalone CUDA build remains available without ATen.

## Run

From the repository root, with nvcc on PATH and both GPUs available, set these paths to local installations. The full run also requires Firefox with WebDriver BiDi, Python websockets 17.4, OpenSSL development headers, and the isolated TRT environment from [trt_setup.sh](trt_setup.sh).

```bash
export QWEN_DIR=/models/qwen3 OLMOE_DIR=/models/olmoe
export WEIGHTS=/models/weights.bin TRT_ENV=/envs/trt
export GPU_PAIR=0,1 CUDA_VISIBLE_DEVICES=1
bash runtime/reproduce.sh
```

Use W4_DIR to reuse an existing calibration directory. Otherwise the script generates one. The script combines independently tested steps. All CPU-only checks against checked-in results run with `python runtime/verify_followup.py`. Never use python -O for these tests. The original smoke suite and historical negative tests remain available. The full run requires a private writable working directory. Raw logits, activation dumps and databases can contain input data.

To run just the accuracy checks with a prepared W4_DIR, use `bash runtime/validate.sh`. The ordinary worker is build/dynamic. The consistency build is consistent/dynamic. Both take the same [arguments](README.md). For example:

```bash
consistent/dynamic "$QWEN_DIR" fp8tc 128 16 32 4 16
consistent/dynamic "$W4_DIR" awq 128 16 32 4 16
WEIGHTS="$WEIGHTS" bash runtime/ordered.sh
```

### Implementation boundaries

* The Qwen consistency path separates the rows of different requests for mean-square reductions, GEMM and causal attention. Its ATen primitives, cuBLAS and CUDA run on the default stream. It gathers the visible pages into temporary contiguous tensors and constructs a per-chunk score tensor. The original CUDA online paged kernel remains in the original worker. Do not attribute paged-kernel performance to consistency mode.
* **fp8ref** uses the original E4M3 row-scaled quantization and an explicit per-projection FP32 expansion for the strict arithmetic comparison. **fp8tc** executes real E4M3×E4M3 Tensor Core operations through cuBLASLt. **fp8mlp** restricts those operations to the MLP, leaving attention in FP32. Both TC modes use a same-format torch._scaled_mm comparator with unit internal scales and fast accumulation. An initial change to an in-place output and a larger workspace selected a different split-K plan and failed. Separate output, explicit unit scale pointers and a 1 MiB workspace matched this version. The hand-written **w8a8** PTX backend is retained as an experimental negative control. A TC-specific check cannot certify that backend or guarantee equality to FP32.
* **awq** and **gptq** use the same group-128 packs and the same independent unpacking reference as before. In the consistency executable MOELAB_W4=force decodes each weight inside an ordered dot product for up to 16 rows per request. Larger spans fall back to one expanded projection. MOELAB_W4=auto selects fusion only when every span is one row. MOELAB_W4=off disables it. The control plane records this choice in the database identity.
* The ordered operator gate is separate from dynamic. It preserves the original policy on the recorded M=1, 7 and 32 projections. Its warp reductions and partial sums are specialized to these shapes and this library version. Other operations stay on cuBLAS. Alternating paired trials time the whole untraced teacher replay, including host copies and synchronization. Two warmups precede nine repeats. The old default remains cuBLAS.
* Initial memory checks reported caching allocator and ATen-owned BLAS handle allocations at exit. The final runtime takes ownership of the projection and batched attention BLAS calls, releases its Lt handle and clears unused allocator storage at exit. The saved memcheck tests use a five-token prompt and two outputs per mode. No suppressions or device reset are used.
* To collect a non-timing trace, run `nsys profile --sample=none --cpuctxsw=none -t cuda --stats=true -o lt-profile consistent/dynamic "$QWEN_DIR" fp8tc 32 4 16 3 8 < runtime/followup/checks/input`. The kernel counts come from CUPTI_ACTIVITY_KIND_KERNEL joined with StringIds by demangledName. The underlying full profiler database stays on the host.

### Console and failure injection

```bash
read -rs -p 'Local key (24+ characters) ' MOELAB_ADMIN_KEY
export MOELAB_ADMIN_KEY
GPU_PAIR=0,1 python runtime/fleet.py "$QWEN_DIR" "$OLMOE_DIR" ./private-db
```

Open http://127.0.0.1:19545 over a private connection. The selector sets X-Model to qwen3 or olmoe on each request. Each has its own tokenizer, queue, process, database and GPU. POST /models/stop refuses to unload busy models. POST /models/start reloads a configured model. There is no arbitrary checkpoint upload or live KV migration between models. Separate tests exercise the console with a temporary profile and a single supervised worker with randomized request sets and four injected kills. The soak uses four fixed token prompts, varying caps and n-gram settings. Five minutes does not establish long-duration production availability. RDMA is deferred.

### Results conventions

The final latency file measures submit through first output, then elapsed time per remaining output and total completion time via synchronized JSONL calls. Excludes startup, loading, tokenization and network. Two warmups and five samples per length and mode are saved, including temperature, SM clock, power, device memory and utilization before and after each set. The initial exploratory records include telemetry polling and development activity, so they are excluded from final latency tables. TRT timing uses another boundary, synchronous generate over fixed batches with two warmups and seven samples. Full-vocabulary TRT diagnostics run separately with output logits enabled. Those BF16 differences remain visible under the FP32 threshold.

Quality uses the first 512 saved Qwen IDs from the fixed corpus, no added special tokens, eight disjoint 64-token windows and 63 one-step predictions in each. The 504 rows are averaged equally. Each scores entry contains negative log probability of the next token, full-vocabulary KL from FP32 to the candidate in nats, and an argmax disagreement indicator. Log probabilities are computed in blocks of eight positions using float64. Quality-run peak MiB values are sampled per process after initialization. They exclude conversion and may miss transients. Separate processes are used per mode. No broad quality or memory guarantee is implied.
