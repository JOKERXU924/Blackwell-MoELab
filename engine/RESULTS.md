# v0.2.0 · Qwen3-0.6B FP32

Run **engine-zdNG7ULH** · one RTX 5090, device 1, CPU 52 · CUDA 12.8.93 · driver 580.105.08 · TF32 off. [Environment and source hashes](results/environment.txt) · [summary](results/summary.csv) · [round 1](results/r1/raw.csv) · [round 2](results/r2/raw.csv) · [round 3](results/r3/raw.csv).

## Wall-clock medians / 墙钟中位数

All times are milliseconds. Each pair shows sequence → prefix256 on identical token inputs. Ratio = median(sequence) / median(prefix256).

|Prompt tokens|Prefill|Engine TTFT|Steady decode per token|TTFT ratio|Decode ratio|
|---:|---:|---:|---:|---:|---:|
|7|5.447 → 4.384|6.155 → 5.092|5.235 → 3.522|1.209×|1.486×|
|32|7.125 → 5.630|7.926 → 6.432|5.236 → 3.524|1.232×|1.486×|
|128|13.986 → 13.700|15.144 → 14.779|5.462 → 3.900|1.025×|1.400×|
|512|20.888 → 19.242|22.564 → 20.976|6.031 → 4.300|1.076×|1.403×|
|1025|37.639 → 35.564|39.593 → 37.452|6.333 → 4.603|1.057×|1.376×|

The comparison uses the engine's own sequence GEMM and full-attention baseline. All four paths appear in the raw data. No comparison against vLLM or Transformers throughput is implied. Gains describe the combined path, including rotation, cache writes and attention. Small differences such as 128-token TTFT require additional runs before generalizing.

表中左侧为本引擎的序列 GEMM 与完整注意力基线，右侧为 prefix256。比值按两组中位数相除计算。这是多项改动共同作用的结果，不能单独归因于分块大小。128 token 的首 token 延迟差距较小，不宜外推。未与外部推理框架比速。

## Protocol / 计时口径

Three fresh processes each run all 20 path/length combinations in seeded shuffled order. Each combination gets two warmups and five measured samples per round. A sample includes prefill, TTFT and eight fixed teacher-forced decode steps. Each path and length has 15 TTFT samples, 15 first-decode samples and 105 steady decode samples (steps 2–8). Median and inclusive P95 are reported separately for host wall time and CUDA events. Sorting and aggregating the complete 3,000 timing rows is reproducible with `python summarize.py results` from engine/.

Prefill ends after final normalization, including a synchronization at that boundary. Engine TTFT starts at the same prompt submission and includes the LM head, logits transfer, host argmax and completion wait. The two intervals overlap. Decode is per forward call including the selected token decision. Timed work includes in-call allocation and transfers, excludes build, conversion, loading, tokenization, model construction and reset. CUDA events span stream boundaries around the call and can include host submission gaps. No profiler was attached. GPU 0 showed zero utilization at monitor samples. Observed peak GPU temperature across the three rounds was 54 °C.

三轮各自启动新进程，按固定种子打乱 20 个配置的运行顺序。每个配置每轮预热两次、正式五次。每组共 15 个预填充和 TTFT 样本，解码首步单列，后七步合计 105 个稳态样本。预填充计至最终归一化并同步，TTFT 从相同起点计至 LM head、logits 回传和 CPU 选词完成，两者不能相加。解码采用固定输入轨迹。包含调用内的内存申请和传输，排除编译、转换、加载、分词、构造和重置。CUDA 事件与墙钟分列。采样期间另一张卡利用率为零。

## Correctness / 正确性

- [Reference](results/report/summary.json) and [per-tensor errors](results/report/errors.csv) cover 19,779 tensors and 95,866,304 FP32 elements. Zero failures. Maximum absolute error was 0 for the recorded same-GPU traces. This is an observation, not a bitwise guarantee across platforms.
- [Layer checks](results/validation/layers.csv) include 11,267 comparisons of prefix256 with sequence. [Masked chunk comparisons](results/validation/trace.csv) include 7,650 comparisons across the three alternative paths. [Untraced execution](results/validation/actual.csv) checks real last-position logits at prefill and each of eight decode steps. KV snapshots are checked at steps 0 and 8. Intermediate KV entries of −1 mean unsampled.
- The CLI rejected a malformed header, stopped at EOS in both modes, and passed the fixed length and 1025-token checks. Export SHA-256 was `843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74`. The reference remains pinned to its original thresholds. Raw model weights and activation dumps stay outside the repository.

同卡 CUDA 参考共比较 19,779 个张量，未发现超差。优化路径另做 11,267 项逐层比较和 7,650 项分块比较。无追踪模式检查每步末位 logits，KV 在预填充结束和解码第八步取快照，表中 −1 表示该步没有采样。CPU 跨后端的旧有误差未在本次解决，长序列采用原生基线。运行 `python audit.py results` 可离线复核。
