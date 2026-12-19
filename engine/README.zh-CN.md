# Qwen3-0.6B 独立 C++/CUDA 推理引擎

[English](README.md) · [实测报告](RESULTS.md) · [原始计时](results/r1/raw.csv) · [逐张量误差](results/report/errors.csv)

本模块支持单请求预填充、增量解码、贪心生成、EOS 与长度终止。原生程序直接接收 token ID，不调用 Python 或 Transformers 执行推理。Python 用于权重导出、分词、独立参考检查和结果统计。此模块独立于仓库根目录的 EP2 实验。

## 环境准备

使用 Linux x86-64、空闲的 RTX 5090、CUDA 12.8 工具链、CMake 3.22 以上、C++17 编译器、OpenSSL 开发包、nvidia-smi 和 Python 3.12。依赖安装后预留至少 6 GiB 磁盘空间。每次重跑都新建目录，保留权重和逐层张量。建议独立创建环境，在仓库根目录执行

```bash
cd engine
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
export MODEL="$(python -c 'import json; from huggingface_hub import snapshot_download; s=json.load(open("spec.json")); print(snapshot_download(s["repo"], revision=s["revision"], allow_patterns=list(s["files"])))')"
```

已有固定快照时可直接指定 MODEL。脚本会检查 [spec.json](spec.json) 所列的 7 个文件、模型 revision 与参考实现哈希。仓库不附带模型权重。

## 一键复现

```bash
DEVICE=0 bash reproduce.sh
```

DEVICE 为按 PCI 总线顺序排列的物理卡编号。脚本只暴露选中的卡，进程内逻辑编号为 0。默认工具链在 /usr/local/cuda-12.8，可通过 CUDA_HOME 修改。测试期间其他卡也要保持空闲。本次实测使用 `DEVICE=1 taskset -c 52 bash reproduce.sh`，CPU 绑定仅对应实测机器。

首行输出本轮目录。入口依次完成全新 CMake 构建、64 MiB 分块导出、文件 SHA-256 校验、损坏输入拒绝、EOS 与长度终止测试、逐层参考比较、长短序列与缓存验证，最后执行三轮计时。任何数值门槛未通过都会停止。成功时末行显示 PASS。

仅需编译原生程序时执行

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build -j3
```

## 文本生成

把 RUN 设为一键脚本首行打印的目录。下例使用普通文本续写，未套用聊天模板。将 DEVICE 设为当前可见的设备编号。

```bash
export DEVICE=0
python tokens.py "$MODEL" --encode "The capital of France is" > "$RUN/input.json"
"$RUN/build/qwen3" "$RUN/export/weights.bin" "$DEVICE" prefix256 "$RUN/input.json" 16 > "$RUN/output.json"
python tokens.py "$MODEL" --decode "$RUN/output.json"
```

原生接口为 `qwen3 WEIGHTS DEVICE generate|prefix256 IDS_JSON MAX_NEW [OFFSET]`，逐层导出使用 `qwen3 WEIGHTS DEVICE trace PLAN NEW_DIRECTORY`。最后一个输出 token 尚未回送，因此 cached_tokens 只包含已提交的输入。generate 每次最多预填充 128 个 token，prefix256 最多 1025 个。基准程序对每个指定长度均整段调用一次。位置上限为 40960，本次实测提示长度最高 1025。

## 算法与验收

- [权重加载](weights.cpp) 核对 QWFP32 文件布局、对齐、形状和张量摘要。LM head 与 embedding 共享权重。[模型](model.cu) 实现 28 层 RMSNorm、QKV、逐头 Q/K 归一化、RoPE、因果 GQA、输出投影、残差、SwiGLU、最终归一化与输出头。K、V 各为 [28, capacity, 8, 128]，每两个查询头共享一个 KV 头。
- FP32 使用 cuBLAS pedantic，关闭 TF32。行主序 X[M,K] 与 W[N,K] 计算 Y=XWᵀ。调用列主序 cuBLAS 时先传 W 并转置，再传不转置的 X，尺寸为 (N,M,K)，主维为 (K,K,N)。分头 QK 和 PV 即使跳过未来键也保持完整 KV 头间距。见 [calls.hpp](calls.hpp)。
- sequence 为序列 GEMM 与完整注意力。final 融合 RoPE 和 KV 写入。查询至少 16 行且总 KV 长度不超过 128 时采用[在线注意力](attention.cuh)，其他情况按至多 128 行查询分块。prefix128 进一步跳过不可见未来键，prefix256 在查询达到 512 行时把块上限提到 256。尾块可能重复计算。整行始终全局归一化。
- [参考工具](compare.py) 使用与原实验相同的短序列 FP32 容差和固定 token 轨迹，核对掩码、位置、缓存前缀、中间张量与全词表 logits。[逐层对照](layers.cpp) 核对 prefix256 与 sequence 的张量，融合路径不导出完整概率矩阵。[长序列检查](bench.cpp) 以原生 sequence 为参考。历史 CPU 跨后端测试存在超差，本版验收限定为同卡 CUDA 参考。
- 在 engine 目录执行 `python audit.py results` 和 `python summarize.py results` 可离线检查覆盖范围并重算计时表，仅需 Python 标准库。完整权重和激活保留在运行机器上。

引擎调用上游 CUDA、cuBLAS 和 OpenSSL。随附 nlohmann/json 3.11.3 保留 [MIT 许可](vendor/LICENSE.MIT)，模型和参考库另行获取。详见 [NOTICE](../NOTICE)。
