# Request isolation and KV lifetime

[中文](README.zh-CN.md) · [Pool](requests.cpp) · [Test](lifecycle.cpp) · [Recorded trace](results/stress.csv)

One host dispatcher manages fixed-capacity slots. Each slot uses the unmodified [native engine](../engine/README.md) with shared read-only FP32 weights and private K/V buffers. A batch validates its entries then performs serial steps in caller order. This does not implement continuous batching, transactional batch rollback or concurrent host dispatch.

### Reproduce

Use the engine build prerequisites, Linux awk, CUDA 12.8 Compute Sanitizer and the engine's exported QWFP32 weights. From the repository root run

```bash
DEVICE=0 WEIGHTS=/absolute/path/weights.bin bash kv/reproduce.sh
python3 -m unittest -v test_kv
```

The GPU command verifies the weight digest and creates kv/runs/kv-XXXXXXXX. It runs one smoke round, 40 stress rounds and two separate memcheck rounds with seed 20261215. Each phase runs [accounting checks](audit.awk). Python independently audits the bundled records without a GPU.

### Ownership and ordering

- Free → Created → Ready. Keys contain request ID, slot ID and generation. Prefill and decode commit length after synchronous host logits and a successful length check. Validation errors leave the request unchanged.
- Ready → Completed, or cancellation/failure → Cancelled/Failed. Failure after writes discards the request on release. The previous committed length is recorded, without attempting to recover partially written KV.
- Release or destruction invalidates ownership immediately. Retiring → Free requires the asynchronous snapshot reader to finish. A CUDA event follows the pinned-host copy on a per-slot stream. If event recording fails, the code waits on that stream. A completed snapshot must be taken before continuing a live request. Generation checks reject stale keys after reuse.

### Run kv-Hmt6fDiR

[Environment](results/environment.txt) · [Checks](results/stress.txt) · [Memcheck](results/sanitizer.txt)

On one RTX 5090, 548 comparisons matched independent per-request SHA256 digests of full final-position logits and committed KV (83,260,928 FP32 logits and 915,439,616 KV bytes compared cumulatively). The churn phase replaced 63 requests with 22 cancellations, 18 injected failures and 23 completions. All 126 stale operations were rejected. Separate memcheck reported zero errors and zero leaked bytes.

At every stress drain, ownership, pending work and logical bytes returned to zero. Three slots × 24 tokens × 229,376 bytes kept 15.75 MiB allocated until pool destruction. CUDA default pool reserved bytes were zero at samples. Device-wide usage stayed at 2,907.25 MiB across drained samples and moved from 507.25 to 511.25 MiB between process checkpoints. The 4 MiB residual is unattributed. Application counters ended at zero. These checks cover this workload only.
