# MoELab Bench 0.5.0

[English](README.md) · [实测报告](RESULTS.md) · [计时与统计口径](PROTOCOL.md)

可从仓库安装或下载 [GitHub Release](https://github.com/JOKERXU924/Blackwell-MoELab/releases/tag/v0.5.0) 中的 wheel。示例配置和实测记录随仓库提供。

工具可以独立安装，支持 CUDA 矩阵测量和 OpenAI 兼容流式服务压测。无需安装 EP2 插件。以下命令从仓库根目录执行，要求 Python 3.10 以上。

```bash
python -m pip install ./benchmark
moelab-bench report benchmark/results/validated/open
```

离线报告只需要标准库。服务压测另装 `python -m pip install './benchmark[llm]'`。GPU 测量请先安装与机器匹配的 CUDA 版 PyTorch。gpu 可选依赖仅声明 torch，不能保证自动选中 CUDA 版本。每次运行使用新的输出目录。

### GPU 算子测量

```bash
moelab-bench gpu --device 0 --config benchmark/examples/gpu.json --out runs/gpu-a
moelab-bench report runs/gpu-a
```

修改 [gpu.json](examples/gpu.json) 中的 [M,N,K]、seed、dtype、warmup、samples 和 inner。支持 float32、float16、bfloat16。单流测量，输入和输出缓冲常驻 GPU。先检查输出有限性，并抽查最多九个元素与 CPU FP64 参考的误差。完整算子回归见[独立算子实验](../operators/README.zh-CN.md)。请选空闲显卡，核对测量前后的温度、频率和负载。

### 服务压测

```bash
# 支持 token ID 的 vLLM 补全接口
moelab-bench llm --base-url http://127.0.0.1:19653/v1 --model lab-qwen \
  --config benchmark/examples/open.json --jobs benchmark/examples/jobs.json --out runs/open-a
# 返回流式 usage 的标准聊天接口
moelab-bench llm --base-url https://example.org/v1 --model your-model \
  --config benchmark/examples/chat.json --jobs benchmark/examples/messages.json --out runs/chat-a
```

将示例地址和模型替换成自己有权测试的服务。地址包含 API 前缀。密钥用环境变量 MOELAB_API_KEY 传入，避免写进 URL。客户端会把工作负载发送到指定服务，请只用可信端点。默认不跟随重定向、不重试。

- [开环](examples/open.json)按固定计划到达，[闭环](examples/closed.json)按固定并发推进，两者循环使用输入。事先配置每轮请求数、轮次、并发上限、预热、超时、温度、SLO 和最大发送延迟。
- [样例](examples/jobs.json)使用适用于本次 Qwen 模型的合成 token ID。换模型时请核对词表或使用文本。每条任务包含 max_tokens 和 prompt 或 messages，前者为文本或 ID 数组，后者是 role、content 消息数组。
- 通用 SSE 接口选择 timing=usage、ignore_eos=false。服务须支持 stream_options.include_usage，返回最终 usage 和 [DONE]。timing=ids 另需 return_token_ids。ignore_eos 也要求服务端支持。计数不依赖 SSE 分块数量。

### 在本机复现实验

准备 [Qwen 固定快照](../engine/spec.json)、[实测环境](RESULTS.md)、已安装的 CLI、curl 和一张空闲 GPU，在仓库根目录执行

```bash
MODEL_DIR=/absolute/path/Qwen3-0.6B DEVICE=0 bash benchmark/validate.sh
```

脚本先检查模型哈希，在三个独立进程测 GPU，然后启动仅监听回环地址的 vLLM，依次运行开环、闭环和 Chat，最后关闭本次服务。可通过 PORT 更换端口。运行目录在 benchmark/runs/validation-*。服务启动、编译和模型加载均在正式计时之外。

每次完整运行生成 config.json、environment.json、samples.jsonl、samples.csv 和 summary.json。report 校验配置及 JSONL 摘要后重算指标。正式测量后返回 2 表示有请求失败或发送延迟超限，要分别看 status 和 schedule_ok。参数错误也可能返回 2。预热失败会停止正式测量。分享前请自行检查私有任务、路径及服务日志。
