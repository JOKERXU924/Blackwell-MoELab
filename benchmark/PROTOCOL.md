# Measurement protocol · 计时口径

## GPU

X[M,K] × W[N,K]ᵀ uses contiguous row-major X and W and a transposed view with strides (1,K). Y[M,N] is preallocated. PyTorch mm selects the implementation. No fusion or cache flush. TF32 and reduced-precision FP16/BF16 reductions are disabled. The output dtype follows inputs. Do not assume identical library kernels across GPUs or dtypes.

CUDA events surround inner calls on the current stream and the CPU waits on the end event. Wall time starts before the first event and ends after that wait. Both divide by inner. Raw units are μs per call. Effective TFLOP/s = 2MNK / median_event_us / 10⁶. This includes stream gaps inside the window. Input setup, validation, warmup and monitoring sit outside samples. Peak allocation is the PyTorch process high-water mark through the checks and timings. nvidia-smi snapshots cover the host GPUs if available.

输入按行连续，W 用转置视图。预分配输出，不融合，不主动清空缓存。关闭 TF32 与半精度降精度归约。输入输出同类型，后端由 PyTorch 决定。单流事件区间和等待结束事件的主机墙钟均除以 inner，单位为每调用微秒。峰值分配包含检查阶段。整卡遥测为前后快照，无法排除采样间的瞬态竞争。

## LLM

- Raw times are monotonic nanoseconds relative to each round. The planned time of open request i is round(i × 10⁹ / rate). A finite worker cap delays sends when saturated. Lag is send minus plan. No planned arrivals are dropped. If any lag exceeds max_lag_ms, schedule_ok is false and the round is unsuitable for offered-rate claims. Closed workers submit the next job after completion. Plan equals send in closed mode. Lag is client delay, not a measurement of server queue time.
- The send timestamp precedes the HTTP call. Completion follows SSE processing and response context exit. Per-event timestamps refer to parsed data, including client and network overhead. Only single-choice streams with stop or length, nonempty output, usable counts and [DONE] qualify. A 4xx response counts as rejected. Other HTTP failures, malformed streams, transport failures and timeouts remain in the denominator. There is no retry or server cancellation accounting.
- TTFT = first token-bearing event minus send. In usage mode it is time to first visible text. TPOT = (last event − first event)/(output tokens − 1). Multi-token outputs in a single event have unknown TPOT and fail the TPOT gate. A one-token output has no TPOT requirement. ITL pools interarrival gaps only from successful ID streams with exactly one token in every token-bearing event. Usage mode provides no ITL. E2E includes the final usage and stream terminator. Time units in summaries are ms.
- SLO good requests must succeed and pass every applicable inclusive bound. SLO fraction divides by all attempted requests. Goodput, successful QPS, output tokens/s and total input+output tokens/s divide their respective counts by the seconds from round origin to final completion, including drain. Token totals exclude unsuccessful requests. Actual counts use reported prompt/completion usage or verified ID lengths. Output counts and latency distributions are conditional on success. Warmups are excluded.
- Percentiles use linear interpolation at (n−1)q. Fewer than 100 observations suppress p99. An empty population reports n=0. Results stay separate by run, round and load model. ID timing is event resolution only. Output contents, correctness, server queue time and internal kernel speed cannot be inferred from this client.

原始时间为相对轮次起点的单调时钟纳秒。开环按序号和到达率确定计划时间，并发上限可能阻塞发送。超出 max_lag_ms 的轮次不能作该到达率的通过证据。闭环完成后立即补入下一请求。发送延迟仅反映客户端，无法推断服务内部排队。

TTFT 从发送到首个 token 事件，usage 模式为首段可见文本。TPOT 为首末事件间隔除以实际输出数减一。多 token 仅单事件时无法计算，按不满足 TPOT 处理。单 token 免除此项。ITL 只统计每次事件恰好一个 token 的完整 ID 流。E2E 计入终止事件和响应关闭。汇总单位为毫秒。

时延仅统计成功请求。错误、拒绝、超时和流中断保留在总尝试数内。SLO 达标率的分母为全部正式请求。达标请求数、成功请求数、成功输出 token 数或成功输入加输出 token 数分别除以轮次开始至最后完成的总秒数，得到 goodput、QPS、输出吞吐或总吞吐，包含尾部排空。分位数线性插值，少于 100 个样本不报 p99。不同负载模式不混算。
