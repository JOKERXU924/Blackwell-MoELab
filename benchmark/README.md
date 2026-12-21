# MoELab Bench 0.5.0

[中文](README.zh-CN.md) · [Measured results](RESULTS.md) · [Protocol](PROTOCOL.md)

Install from the repository with the commands below or use the wheel attached to the [GitHub release](https://github.com/JOKERXU924/Blackwell-MoELab/releases/tag/v0.5.0). Example configs and recorded runs live in the repository.

One CLI measures resident CUDA matrix multiplication or a streaming OpenAI-compatible endpoint. It runs independently of the EP2 plugin. Start in the repository root with Python 3.10+.

```bash
python -m pip install ./benchmark
moelab-bench report benchmark/results/validated/open
```

The offline reporter uses the standard library. Install the LLM client with `python -m pip install './benchmark[llm]'`. For GPU runs, install a CUDA build of PyTorch for your system first. The optional gpu extra declares torch but does not choose a CUDA build. Use new output directories for every run.

### GPU

```bash
moelab-bench gpu --device 0 --config benchmark/examples/gpu.json --out runs/gpu-a
moelab-bench report runs/gpu-a
```

Edit [gpu.json](examples/gpu.json) to choose distinct [M,N,K] triples, seed, dtype (float32, float16 or bfloat16), warmup calls, samples and inner repetitions. The bench uses one PyTorch CUDA stream, seeded resident inputs and an output buffer. It checks all outputs for finiteness and compares up to nine entries to a CPU FP64 reference. This is a smoke check. See [operator tests](../operators/README.md) for the separate kernel suite. Select an idle GPU and check before/after telemetry for contention.

### Streaming inference

```bash
# Token-ID completions on the validated vLLM server
moelab-bench llm --base-url http://127.0.0.1:19653/v1 --model lab-qwen \
  --config benchmark/examples/open.json --jobs benchmark/examples/jobs.json --out runs/open-a
# Standard chat server reporting final stream usage
moelab-bench llm --base-url https://example.org/v1 --model your-model \
  --config benchmark/examples/chat.json --jobs benchmark/examples/messages.json --out runs/chat-a
```

Replace the URL and model. Set MOELAB_API_KEY in your environment if needed. Only use trusted endpoints. The client sends the supplied workloads to that server. It does not follow redirects or retry requests. The base must include the API prefix. Do not put credentials in it.

- [Open](examples/open.json) fixes the arrival schedule. [Closed](examples/closed.json) runs a fixed number of workers. Both cycle through the supplied jobs. Set warmup, rounds, requests per round, concurrency cap, timeout, temperature, latency SLOs and maximum send lag before collecting data.
- [Token jobs](examples/jobs.json) are synthetic IDs for the tested Qwen model. For another tokenizer, provide valid IDs or text prompts. A job contains max_tokens and either prompt (text or IDs) or messages (role/content pairs). Use one endpoint per run.
- For general chat or completions SSE, select timing=usage and ignore_eos=false. The server must support stream_options.include_usage and send final usage and [DONE]. For timing=ids the server must also support return_token_ids. Enabling ignore_eos requires server support. No token counts are inferred from chunk counts.

### Repeat the published validation

Use the pinned Qwen snapshot from [engine/spec.json](../engine/spec.json), the Linux environment in [RESULTS](RESULTS.md), the installed CLI, curl and an idle GPU. From the repository root run

```bash
MODEL_DIR=/absolute/path/Qwen3-0.6B DEVICE=0 bash benchmark/validate.sh
```

This verifies checkpoint hashes, benchmarks GPU shapes in three fresh processes, starts a local server on loopback (override PORT if necessary), runs open, closed and chat, and stops its server. See benchmark/runs/validation-* for local logs. The public records exclude server logs. Server startup, compilation and loading are outside both benchmarks.

Each complete run contains config.json, environment.json, samples.jsonl, samples.csv and summary.json. The report command verifies the recorded config and JSONL hashes and recomputes statistics. Status 2 after measurement flags failed requests or excessive send lag. Inspect both fields separately. A failed warmup aborts before formal samples. CLI argument errors can also return 2. Results are local. Review job data and logs before sharing.
