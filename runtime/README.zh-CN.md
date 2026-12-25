# 双卡原生推理实验

[最新修复与复测结果](FOLLOWUP.zh-CN.md) · [复现命令](FOLLOWUP.md)。下文保留初版实验结果，新增模式和修复请看复测报告。

[安装与命令](README.md) · [验证脚本](verify.sh) · [离线复核](review.py) · [逐项原始记录](results/)

开发分支基于 v0.5.0。以下结论限于同机两张 RTX 5090、CUDA 12.8、固定检查点和本目录测试输入。没有做正式吞吐测量。模型权重、构建物、环境和用户数据均不随包分发。

## 运行

在仓库根目录设置 QWEN_DIR、OLMOE_DIR 为本地模型目录。版本和依赖见英文文档。运行下列命令，第二条只核对包内记录。

```bash
CUDA_VISIBLE_DEVICES=1 GPU_PAIR=0,1 bash runtime/verify.sh
python runtime/review.py
```

控制台用以下命令启动。浏览器打开 http://127.0.0.1:19545 并输入同一密钥。使用远程工作站时通过 SSH 本地转发访问。每个模型或二进制版本使用独立数据库。省略 --devices 时沿用当前可见设备，不做跨卡切换。

```bash
read -rs -p '输入至少 24 个字符的私有密钥 ' MOELAB_ADMIN_KEY
export MOELAB_ADMIN_KEY
python runtime/control.py --db runtime.sqlite --devices 0,1 -- build/dynamic "$QWEN_DIR" fp32 256 16 64 8 32
```

页面可输入原始文本或 token ID，设置生成上限、位置偏移和草稿长度，提交、取消或查看输出，查看排队、批次耗时、页占用、重启和推测统计。文本直接分词，不套用聊天模板。专家热图可加载任意矩形非负整数 JSON 矩阵，每行对应一层。已测真实 HTTP 接口和 JavaScript 语法，浏览器交互未完整验收。

## 执行边界

* [dynamic.cu](dynamic.cu) 与 [forward.inc](forward.inc) 直接读取 BF16 safetensors。Qwen3-0.6B 使用逐头 Q/K 归一化和 tied head。OLMoE 使用整投影归一化、64 个专家、top-8，按专家编号累加，路由权重取完整 softmax 概率并在 Down 之后乘一次。当前 OLMoE 在 CPU 选路，专家串行计算。每个进程只驻留一个模型。
* [scheduler.inc](scheduler.inc) 每轮接纳和轮转请求，优先保证活动请求各有一行，再分配剩余预算。入场先预留最大所需页数，实际按需取页。FIFO 队首可能阻塞，未做抢占。[kernels.cuh](kernels.cuh) 直接按页表访问 KV，分块执行全局在线 softmax。同步拷回 logits 后才能释放页。取消校验 generation。草稿基于历史 n-gram，目标模型验证后截断不匹配分支并归还多余页。
* [control.py](control.py) 使用单写者锁、SQLite WAL 和配置及模型内容摘要。最多 128 个未完成请求。同 ID 同内容可重复提交，冲突被拒绝。重启后用已提交 token 重建 KV，连续失败三次标记失败。数据库含明文输入输出，只供受信任的本机使用。进程间恢复未覆盖主机掉电、磁盘损坏、多副本选主和跨机容灾。
* [transport.py](transport.py) 本机双卡通过 NCCL 传输 2,064,384 字节 FP32 KV，接收端检查摘要并从第一个生成 token 继续，8 个输出与原请求一致，完整提示重算为 0。包含主机暂存。第二台主机和活动 IB 网卡缺失，跨机 RDMA 保持 BLOCKED。此路径独立于 vLLM NIXL。
* [trt_worker.py](trt_worker.py) 用独立环境运行 TensorRT-LLM。最初遇到 libpython 搜索路径、PyArrow 27 与 NumPy 1.26 不兼容、MPI 默认拉起超时。修正库路径，固定 PyArrow 20，TP1 单进程通过。TensorRT BF16 短请求输出 [60, 284, 220, 16]，与原生 FP32 相同。未验证完整 logits。该适配器按整批返回，不支持批内中断、非零位置偏移或推测。

## 误差与回退

[run-aIrEEIAd 最终复跑](results/final.txt) 返回 0，Q.json、O.json 与 projections.json 均与前一轮逐字节一致。run-tKsiyXyR 保存 Qwen 和 OLMoE 混批、量化与传输结果。每个模型检查 15 个请求片段，逐请求独立参考沿用相同 token 轨迹。logits 的绝对、相对容差为 2e-4、5e-5，KV 为 5e-5、3e-5。按元素判断，重复检查历史 KV。top-1 统计所有被检查位置。以下为超差元素与分叉位置数。

|路径|参考|logits|KV|top-1|
|---|---|---:|---:|---:|
|Qwen FP32|FP32|0|0|0|
|OLMoE FP32|FP32|0|0|0|
|Qwen GPTQ|同格式|0|0|0|
|Qwen AWQ|同格式|0|6|0|
|Qwen W8A8|同格式|4849281|3611476|3|
|Qwen GPTQ|FP32|5012342|5096047|15|
|Qwen AWQ|FP32|5012174|5093519|10|
|Qwen W8A8|FP32|5008596|5075143|5|

所有低精度路径均需显式选用，默认保留 FP32。设置 QUANT=1 运行完整量化对照，出现数值拒绝时脚本保留结果并返回 4。不能由这些结果推断语料质量、显存节省或速度收益。

* [quantize.py](quantize.py) 对固定种子 5090 的 4×64 合成输入采集激活，AWQ 搜索通道缩放，GPTQ 采用块对角 Hessian 和组内顺序反馈。K 维每 128 个数一组，非对称 4 位，低半字节在前。196 个投影各方案分别占 238,551,040 字节，含量化元数据。执行时用单投影 FP32 工作区展开，未实现任意第三方打包格式导入。
* W8A8 使用 E4M3、权重逐输出通道和激活逐行缩放、FP32 累加。保留 [QMMA 指令](results/instructions.txt) 和 [memcheck](results/memcheck.txt)。run-hexq2U2b 的标量除法参考有 67,502 个元素超差。改用与 CUDA 一致的张量除法后，[392 次同输入投影](results/projections.json) 在原算子容差 3e-4 + 1e-4 × |参考值| 下全部通过。[自由前向](results/drift.json) 第一个不同的激活编码位于第 0 层 o_proj，输入最大差 2.25e-6。整模型同格式仍拒绝。
* run-gate-d5JjOnEV 通过 [gate.sh](gate.sh) 只在原引擎最后一层 MLP 允许自研调度，53 次替换，19,779 项张量检查均通过。[完整策略原有 117 个超差](../operators/results/model_gate/gate.txt) 继续保留。该子集没有默认启用。
* [恢复日志](results/recovery.txt) 覆盖三请求 n-gram 对照和进程故障。52 个提议接受 47 个、回滚 5 个。第 4 个 token 后杀掉 GPU 0 的进程，GPU 1 重建并完成 24 个 token。另测关闭并重新打开数据库。两次输出与独立运行一致。[HTTP 测试](results/http.txt) 覆盖鉴权、文本往返、取消、幂等、路由计数和持久化。长度 133、页大小 4 和 17 的 9 轮 logits 与 KV 逐位一致。
