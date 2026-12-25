# Blackwell-MoELab

**v0.6.0** · [中文](README.zh-CN.md) · [Runtime and reproduction](runtime/FOLLOWUP.md) · [Release audit](RELEASE_AUDIT.md) · [File inventory](FILE_REVIEW.csv)

Inference correctness and serving capacity on two RTX 5090 GPUs. The native engine, consistency build, TensorRT adapter and vLLM EP2 experiments run separately. Dashed edges show optional backends.

```mermaid
flowchart TB
    B["Browser / HTTP"] --> S["Local supervisor · SQLite WAL"]
    S --> Q["GPU 0 · Qwen3"]
    S --> O["GPU 1 · OLMoE"]
    Q --> N["C++ / CUDA · paged KV"]
    O --> N
    Q -.-> C["Optional ATen + cuBLASLt · FP8 / INT4"]
    S -.-> T["Separate TensorRT-LLM worker"]
    E["vLLM · OLMoE EP2"] --> R["Two-rank replay and capacity"]
    N --> V["Tensor checks and failure tests"]
    C --> V
    T --> V
```

|Experiment|Measurement|Scope|
|---|---|---|
|[BF16 EP2](results/points.csv)|11 → 15 requests/s|Same-host shared-memory setting. 16 requests/s failed|
|[FP32 teacher replay](runtime/followup/ordered-times.csv)|cuBLAS 103.87 ms, custom 119.89 ms|Median of nine runs. Custom was 15.4% slower|
|[MLP-only FP8](runtime/followup/quality/fp8mlp.json)|KL 0.01168, PPL ratio 0.9844|504 predictions, sampled peak 2446 MiB|
|[Local fault injection](runtime/followup/soak.jsonl)|2,517 completed, 328 cancelled, four restarts|300.54 s, no divergence in completed jobs|

The original PTX FP8 path still diverges. Full-projection FP8 and INT4 missed quality targets. Cross-host RDMA remains unverified. Check the saved evidence without a GPU using the commands below.

```bash
python verify_distribution.py
python runtime/review.py
python runtime/verify_followup.py
python -m unittest discover -q
```

|Module|Model|Start here|
|---|---|---|
|v0.6.0 · Paged inference, quantization and recovery|Qwen3, OLMoE|[Runtime](runtime/README.md) · [Validation](runtime/FOLLOWUP.md)|
|v0.5.0 · MoELab Bench|CUDA matmul and streaming completions/chat|[Standalone CLI](benchmark/README.md) · [Protocol](benchmark/PROTOCOL.md) · [Measurements](benchmark/RESULTS.md)|
|v0.4.0 · KV slots, export and grouped experts|Qwen3-0.6B FP32, OLMoE BF16|[KV lifecycle](kv/README.md) · [Reproduce](research/README.md) · [Evidence](RESEARCH.md)|
|v0.3.0 · CUDA operator lab · one GPU|Qwen3-0.6B shapes, FP32 and FP16 inputs|[Reproduce](operators/README.md) · [Results and model rejection](operators/RESULTS.md)|
|v0.2.0 · Native C++/CUDA, one GPU|Qwen3-0.6B FP32|[Build, test and benchmark](engine/README.md) · [Results](engine/RESULTS.md)|
|v0.1.0 · vLLM EP2, two GPUs|OLMoE BF16|[Replay and capacity](#reproduce) · [Results](results/points.csv)|

Use separate environments for these modules. The rest of this page describes EP2.

[中文说明](README.zh-CN.md) · [Measurements](results/points.csv) · [Reverse-order check](results/paired_points.csv) · [Replay errors](results/replay.csv) · [Apache-2.0](LICENSE)

## Findings

On the tested dual-socket system, both ranks used NCCL shared memory across NUMA nodes. Changing only the transport setting `NCCL_SHM_LOCALITY=1` in the P31 model path raised the highest confirmed arrival rate from **11 to 15 requests/s**. At those respective loads, observed output rose from 369.25 to 503.52 tokens/s. The 16 requests/s check failed the queue drift criterion. These are finite-window measurements, not a production guarantee. Do not assume the setting helps on another topology.

|300-request run|Arrival/s|Queue P95 ms|TTFT P95 ms|TPOT P50 ms|64-token E2E P95 ms|Goodput req/s|
|---|---:|---:|---:|---:|---:|---:|
|expert|11|0.25|100.07|16.67|1185.41|11.00|
|local|11|0.27|63.46|9.16|644.67|11.00|
|expert|12|632.82|736.63|20.15|2020.14|2.64|
|local|12|0.27|64.72|9.76|728.00|12.00|
|local|15|0.30|67.29|15.28|1006.09|15.00|

The 12 requests/s result was also checked in reverse deployment order. Goodput was 1.73 versus 12.00 requests/s. An attempt at 11 requests/s missed the client send deadline and remains in the CSV with `valid=False`. A previous run of the unmodified expert path failed at 11 requests/s. Near saturation, repeat both sides before attributing regressions. The first local run enabled NCCL initialization logs. The reverse pair used matching logging settings.

## Reproduce

Offline checks use only Python's standard library.

```bash
git clone https://github.com/JOKERXU924/Blackwell-MoELab.git
cd Blackwell-MoELab
python -m unittest -v
```

GPU runs require Linux, Python 3.12, two idle 32 GiB RTX 5090s, the pinned model, and the CUDA 12.8 stack in [versions.txt](versions.txt). Tested with driver 580.105.08. Use an isolated environment. The public code uses vLLM 0.11.0 internals and the V1 engine. Keep Python assertions enabled. Allow at least 5 GiB of additional disk space per invocation for full logits and logs.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
export OLMOE="$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download("allenai/OLMoE-1B-7B-0924-Instruct", revision="7f1c97f440f06ce36705e4f2b843edb5925f4498"))')"
bash run.sh local smoke
```

The script uses the local checkpoint offline. If supplying an existing directory, verify its revision yourself. Run these commands sequentially for the baseline and candidate.

```bash
bash run.sh expert bench
bash run.sh local bench
```

Each invocation builds a new eager BMM reference, then compares the chosen path on both traces. `replay` stops there. `smoke` additionally runs ten HTTP requests. `bench` proceeds to the full scan on loopback port 18751 and stops the service on exit. Inspect the printed `runs/ep-*/` directory for model logs, output IDs, per-row checks, raw HTTP and scheduler events and `raw/points.jsonl`. The script retains large files. Run stations separately and clean completed run directories when no longer needed.

|Arm|Decode CUDA Graph|Mixed projection grouping|Indexed experts|SHM locality|
|---|---|---|---|---|
|graph|yes|off|off|default|
|mixed|yes|on|off|default|
|fusion|yes|off|on|default|
|expert|yes|on|on|default|
|local|yes|on|on|1|

These arm names are the first argument of `run.sh`. All use the same TP and EP ranks [0, 1], DP=PP=1, BF16, top-8 without renormalization, 8 sequences, a 1024-token budget, 256 KV blocks of 16 tokens, chunked prefill on, APC and async scheduling off. Rerun `expert` to use default SHM locality. The setting is process-local.

## What the code checks

- [Plugin](moelab_ep/model.py) loads the checkpoint through vLLM. The [owner path](moelab_ep/owner.py) partitions experts across two ranks. [Indexed Triton kernels](moelab_ep/indexed.py) gather input rows and scatter Down outputs to original top-k slots. The routing weight is applied once after Down. The two ranks combine branch slots before the FP32 sum.
- [Projection controls](stable.py) keep prefill requests separate and group adjacent decode rows. [Parity hooks](parity.py) reconstruct projections. Decode graphs use sizes 1 through 8. The scheduler hook records first scheduling time and does not replace scheduling policy.
- Each trace replays 150 synthetic requests and 5,040 generated tokens. The two traces have 750 and 768 steps, respectively. The direct trace includes three extra logits rows at chunk boundaries. [Checks](check.py) compare 50,304 logits per row against the same-schedule eager reference. Maximum absolute error ≤0.5, relative L2 ≤0.02, cosine ≥0.9998, unchanged top-1 and matching reference IDs are required. This tests consistency against the project reference, not model quality against another framework. HTTP runs check token IDs only.
- [Client](client.py) repeats the 50-request synthetic [plan](plan.json) in the original order, scaling interarrival times. Five equally frequent shapes are 8→64, 512→8, 512→64 and shared or independent 192→16. Greedy, ignore EOS. The [measurement code](measure.py) excludes 25 planned arrivals on either end of 150 or 300 requests. Arrival lag above 10 ms invalidates an entire attempt. Output throughput counts actual received tokens inside the time window.
- Goodput counts successful window arrivals with TTFT ≤350 ms, TPOT ≤35 ms and E2E ≤1300 ms divided by window seconds. TPOT is the first-to-last token interval divided by output count minus one. Queue time runs from scheduler admission to first allocation. Latency percentiles use inclusive interpolation. Sustainability requires no failures, at least 95% as many completions as planned arrivals inside the window, and ≤100 ms growth between the first and last 30 queue medians. Both screening and confirmation must pass.
- Historical aggregate tables retain negative trials. The experimental trim, fix and tile variants in the CSVs are outside this core release. The [transport table](results/network.csv) is a separate synthetic all-reduce measurement in microseconds. A copy-engine trial timed out and produced no timings. Python resource tracking emitted shutdown warnings in the original replay runs. No claim of leak-free IPC is made. Private request logs, machine identifiers, checkpoints and multi-gigabyte logits are excluded.

## Attribution

Project extensions include the registration alias, routing and expert kernels, projection controls, replay and measurement tools. [vLLM 0.11.0](https://github.com/vllm-project/vllm/tree/v0.11.0) provides OLMoE loading, routing primitives, scheduling, attention, graph execution, KV management and collective interfaces. Computation and communication also depend on [PyTorch](https://github.com/pytorch/pytorch), [Triton](https://github.com/triton-lang/triton) and [NCCL](https://github.com/NVIDIA/nccl). Obtain [OLMoE](https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct/tree/7f1c97f440f06ce36705e4f2b843edb5925f4498) separately. The project license applies to this repository's contributions. See [NOTICE](NOTICE).
