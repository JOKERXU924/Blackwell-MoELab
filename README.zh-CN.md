# Blackwell-MoELab

**v0.6.0** · [English](README.md) · [复测报告](runtime/FOLLOWUP.zh-CN.md) · [复现命令](runtime/FOLLOWUP.md) · [发布审查](RELEASE_AUDIT.md) · [逐文件清单](FILE_REVIEW.csv)

在双 RTX 5090 上研究有限显存下的推理正确性和服务容量。独立 CUDA 推理、可选的一致性程序、TensorRT 和 vLLM EP2 分开运行。图中虚线表示可选后端。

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

|实验|实测结果|边界|
|---|---|---|
|[BF16 EP2](results/points.csv)|11 → 15 请求/秒|同机共享内存设置，16 请求/秒未通过|
|[FP32 教师轨迹](runtime/followup/ordered-times.csv)|cuBLAS 103.87 ms，自研 119.89 ms|9 次中位数，自研慢 15.4%|
|[仅 MLP FP8](runtime/followup/quality/fp8mlp.json)|KL 0.01168，PPL 比值 0.9844|504 个预测位置，显存采样峰值 2446 MiB|
|[单机故障注入](runtime/followup/soak.jsonl)|2,517 完成，328 取消，4 次重启|300.54 秒，完成请求无分叉|

原手写 FP8 仍有分叉。全投影 FP8 和 INT4 未达到全部质量目标。跨机 RDMA 未验证。无需 GPU 即可运行以下命令核对归档数据。

```bash
python verify_distribution.py
python runtime/review.py
python runtime/verify_followup.py
python -m unittest discover -q
```

|模块|模型|入口|
|---|---|---|
|v0.6.0 · 分页推理、量化与本机恢复|Qwen3、OLMoE|[使用说明](runtime/README.zh-CN.md) · [结果](runtime/FOLLOWUP.zh-CN.md)|
|v0.5.0 · MoELab Bench|CUDA 矩阵乘与流式推理服务|[独立安装](benchmark/README.zh-CN.md) · [计时规范](benchmark/PROTOCOL.md) · [实测](benchmark/RESULTS.md)|
|v0.4.0 · KV 管理、流式转换和分组专家|Qwen3-0.6B FP32、OLMoE BF16|[KV 测试](kv/README.zh-CN.md) · [复现](research/README.zh-CN.md) · [证据索引](RESEARCH.md)|
|v0.3.0 · 单卡 CUDA 算子实验室|Qwen3-0.6B 形状，FP32 与 FP16 输入|[一键复现](operators/README.zh-CN.md) · [实测和整模超差](operators/RESULTS.md)|
|v0.2.0 · 单卡 C++/CUDA 引擎|Qwen3-0.6B FP32|[一键构建与验证](engine/README.zh-CN.md) · [实测报告](engine/RESULTS.md)|
|v0.1.0 · 双卡 vLLM EP2|OLMoE BF16|[重放与容量测试](README.md#reproduce) · [实测结果](results/points.csv)|

各模块分别安装依赖。以下内容介绍 EP2。

[安装和复现](README.md#reproduce) · [完整测量表](results/points.csv) · [反序复测](results/paired_points.csv) · [重放误差](results/replay.csv)

## 主要结果

在同一台跨 NUMA 节点的双卡主机上，保留混合投影分组与专家融合，设置 `NCCL_SHM_LOCALITY=1`。最高通过两轮判据的到达率从 11 升到 15 请求/秒。各自容量档的实测输出吞吐从 369.25 升到 503.52 token/s。16 请求/秒仍有持续积压。

|固定 12 请求/秒，长复测|原配置 expert|优化配置 local|
|---|---:|---:|
|调度排队 P95|632.82 ms|0.27 ms|
|首 token 延迟 P95|736.63 ms|64.72 ms|
|每输出 token 时间中位数|20.15 ms|9.76 ms|
|64 token 长输出端到端 P95|2020.14 ms|728.00 ms|
|满足全部时延目标的请求/秒|2.64|12.00|

各档连续发送 300 条，扣除头尾各 25 条后按计划到达的 250 条统计达标率。目标同时要求 TTFT ≤350 ms、TPOT ≤35 ms 和 E2E ≤1300 ms。原配置 55 条达标，优化配置 250 条达标。调换启动顺序后再次测得 1.73 和 12.00 请求/秒。无效重试保留在表中。

这些结果仅覆盖指定硬件、NCCL 2.27.3 和周期性合成请求。相同配置以往在临界档也出现过波动。建议在目标主机上逐项复测。不要将这里的收益解释为相对原生 vLLM 的加速。

## 如何验证

在仓库根目录执行 `python -m unittest -v`，仅依赖 Python 标准库。双卡测试需要 Linux、Python 3.12、两张空闲 RTX 5090 和固定版本的 OLMoE 模型。先按[英文说明](README.md#reproduce)安装依赖并设置 OLMOE，随后依次运行

```bash
bash run.sh local smoke
bash run.sh expert bench
bash run.sh local bench
```

每次运行都从头计算 eager BMM 参考。base 和 direct 各重放 150 条，逐行比较全词表 logits，并检查生成 ID 和两卡实际 Graph 回放次数。运行目录中保留较大的浮点文件。基准请求发送至本机 18751 端口，退出时关闭本次服务。

首版聚焦 EP2 核心。历史表中的 trim、fix、tile 是未采用的实验分支，不在首版运行入口内。独立通信测试中复制引擎候选曾超时。原实验重放结束时有 Python 共享内存清理告警。未公开模型权重、个人数据、原始请求日志、机器标识或大体积 logits。

代码采用 [Apache-2.0](LICENSE)。上游框架、通信库和模型的贡献范围与链接见 [Attribution](README.md#attribution)。
