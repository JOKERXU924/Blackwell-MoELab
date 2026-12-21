# RTX 5090 validation · 实测记录

[Protocol](PROTOCOL.md) · [Hardware snapshots](results/validated/before.csv) · [Service snapshot](results/validated/serving.csv) · [After shutdown](results/validated/stopped.csv)

Linux, Python 3.12.16, GPU 1 of two GeForce RTX 5090 cards, driver 580.105.08, PyTorch 2.8.0+cu128, aiohttp 3.14.5, vLLM 0.11.0. One GPU per test. The vLLM server used Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, BF16, TP=1, eager execution, prefix caching off, max length 2048, max sequences 8. See [launch parameters](validate.sh) and [checkpoint hashes](../engine/spec.json). Each subdirectory's environment.json identifies its run and config digest.

## Matmul · 单卡矩阵乘

[Run 1](results/validated/gpu1/summary.json) · [Run 2](results/validated/gpu2/summary.json) · [Run 3](results/validated/gpu3/summary.json) · [Raw example](results/validated/gpu1/samples.csv)

FP32, warmup 10, 40 windows × 20 calls per shape and process. Each column reports a process median, in μs/call. Wall shows the median of three process medians.

|M × N × K|Event 1|Event 2|Event 3|Wall|
|---|---:|---:|---:|---:|
|1 × 2048 × 1024|13.379|13.542|13.375|14.117|
|17 × 2049 × 1025|18.638|18.967|18.533|19.370|
|128 × 3072 × 1024|44.211|44.098|44.106|44.935|
|512 × 2048 × 2048|92.702|92.727|92.622|93.462|

事件列分别列出三次独立进程的单调用中位数，墙钟列取三次中位数的中位数。仅测 PyTorch FP32 路径。框架发射开销与既有 C++ 算子实验不同。

## Streaming service · 服务压测

Three rounds of 36 requests per completions mode, four warmups per mode. Each round cycles through 32→48, 512→8, 256→32 and 64→16 token jobs. Greedy decoding, ignore_eos=true. Fixed SLO limits TTFT ≤350 ms, TPOT ≤35 ms and E2E ≤1500 ms. Each reported value is the median of round statistics. Chat uses a separate eight-request usage-only smoke test.

|Run / mode|Schedule|Good / attempted|TTFT p50 / p95 ms|TPOT p50 ms|E2E p95 ms|Output tok/s|Goodput req/s|
|---|---|---:|---:|---:|---:|---:|---:|
|[Pilot open, cap 4](results/pilot/open/summary.json)|**Invalid**|108/108|28.44 / 29.94|14.74|725.76|240.37|9.25|
|[Validated open, cap 16](results/validated/open/summary.json)|12 req/s|108/108|26.28 / 31.68|14.52|712.50|277.94|10.69|
|[Validated closed](results/validated/closed/summary.json)|4 workers|108/108|28.25 / 33.80|14.62|716.44|252.66|9.72|
|[Chat smoke](results/validated/chat/summary.json)|2 workers|8/8|75.29 / 85.43|14.49|545.92|120.95|3.78|

The [pilot](results/pilot/open/samples.jsonl) missed its fixed arrival schedule in all three rounds. Although post-send SLOs passed, worst lag reached 600.48 ms. The [repeat](results/validated/open/samples.jsonl) changed only the open-loop client cap from 4 to 16, with the same schedule, inputs, SLOs and server settings in a fresh process. Peak observed in-flight was 6 and worst lag was 2.26 ms or less, below the 10 ms gate. All 108 requests completed with 2,808 output tokens. Drain time explains why 12 planned req/s gives lower measured goodput. This short run does not establish maximum sustainable throughput. No request-level p99 is claimed.

初测并发上限 4 时，三轮均未按计划发送，虽然发送后的 SLO 全部通过，仍不能据此宣称服务支持 12 req/s。复测保持请求流与服务配置，重新启动进程，仅将开环客户端上限提高到 16。实际峰值并发为 6，最大发送延迟不超过 2.26 ms。每种补全模式各 108 条成功请求，共计每种 2,808 个输出 token。开环 goodput 计入排空时间。结果不代表最大持续容量。表格取各轮统计量的中位数，Chat 单列为可见文本口径。初测的闭环、Chat 和 GPU 记录也保留在 [pilot](results/pilot/)。

vLLM emitted a process-group destruction warning on shutdown. The final GPU 1 sample returned to 2 MiB. This is a device snapshot, not a leak test. 服务退出时出现 NCCL 进程组销毁警告，退出后整卡显存采样回到 2 MiB。未据此作无泄漏结论。

## Loopback diagnostics · 本地故障注入

Run `python benchmark/check_failures.py` with the installed LLM client. A test server on loopback returned one valid stream, one HTTP 429, one timeout and one stream missing [DONE]. The measured SLO fraction was 1/4. No error body was retained. 该检查使用独立的本地测试端点，四条请求全部计入分母，结果与真实模型性能表分开。
