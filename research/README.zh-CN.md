# Blackwell-MoELab 研究交接

[离线索引](index.html) · [English](README.md) · [文件校验表](manifest.csv) · [证据边界](../RESEARCH.md)

先打开 index.html，可按阶段、主题或文件名检索。仓库根目录执行 `python -m unittest -v` 可在无 GPU 环境下检查随附数据。用 `python research/catalog.py` 从表格重新生成索引。Python 3.10 以上，无需联网。测试通过表示归档与所列不变量一致，已拒绝的候选仍然保留。

## 本轮复测

### P08 权重导出

Linux、taskset、nvidia-smi、Python 3.12.16、PyTorch 2.8.0+cu128、NumPy 2.2.6、safetensors 0.8.0。按[规格](exports/baseline/spec.json)准备 Qwen3-0.6B。ANCHOR 指向独立保存的 P02 目录，内含 weights.bin、manifest.json、source-index.json。若无历史文件，可用下列首条命令生成新参考，此时仅验证当前两条实现一致。保留 23 GiB 临时空间，另计模型和参考文件。

```bash
export MODEL=/absolute/path/Qwen3-0.6B ANCHOR=/absolute/path/new-anchor
python3 research/exports/baseline/export_weights.py --model-dir "$MODEL" --output "$ANCHOR"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
CORES=52-55 python3 research/exports/replay.py
```

请按本机可用核调整 CORES。运行 export-jy98i_qs 核对了八次导出和历史参考，每份 2,384,284,689 字节。[整文件](exports/results/file_sha256.csv)和[310 个物理张量及共享引用](exports/results/tensor_sha256.csv)的摘要一致。额外输出在 exports/runs，临时权重随测试结束自动清理。

|[独立子进程](exports/results/rss.csv)|次数|峰值 RSS 中位数 MiB|进程墙钟中位数 s|
|---|---:|---:|---:|
|原始导出|3|5242.59|24.13|
|64 MiB 流式|3|129.29|11.41|
|64 MiB 加载原版依赖|1|612.66|13.63|
|16 MiB 流式|1|54.65|11.48|

RSS 是 Linux 子进程峰值。主对照同时改变依赖导入和缓冲策略。单次匹配导入仅作诊断。系统页缓存、GPU 显存和 RSS 口径独立。固定顺序未清空 OS 缓存，墙钟不作跨机承诺。

### P11 单卡专家与 P15 边界

在空闲 RTX 5090 上使用 Linux、uv 和[锁定环境](history/p11/source/lock.json)。OLMoE 指 allenai/OLMoE-1B-7B-0924-Instruct 固定版本。需要能构建 uv_build 0.13.7 至 0.14 之前版本。插件只安装到新建运行目录，原生、单层、全层分别启动。运行前检查模型摘要，模型和激活文件不随包分发。

```bash
export OLMOE=/absolute/path/olmoe
sha=$(realpath research/experts/results/weights.sha256)
(cd "$OLMOE" && sha256sum -c "$sha") && DEVICE=0 bash research/experts/full.sh
```

运行 full-kb0qi8Ru 和 experts-qNiUEEil 使用 GPU 1。原生采集后对层 0、7、15 分别测试 5、17、65 个 token，另有 5 组随机夹具。[逐阶段数据](experts/results/stages.jsonl)保留分支和逆排列。[单层](experts/results/one_diff.json)与[全层](experts/results/all_diff.json)各比较 4 条固定轨迹 × 8 步 × 50,304 维 logits，最大绝对差均为 0。[执行计数](experts/results/all.json)为每层 34 次。此结果仅覆盖本配置。W8A16 在 K=71、1024、2048 和组宽 16、64 的六项[夹具](experts/results/fixture.txt)与显式反量化参考相同。未重跑完整量化模型、服务性能或双卡压测。

## 历史资料使用方式

history 是按阶段挑选的源码与数据，部分脚本依赖原实验目录、原始输入或其他阶段，不作为独立启动入口。CSV 保留原始统计值。请求和进程标识已替换为关联别名，详见[发布审查](../RELEASE_AUDIT.md)。P10 的 workers.json 从三种模式中抽取运行计数。P13 的 transfers.jsonl 按正式请求 ID 关联原始 P、D 和客户端记录，保留传输、调度和释放字段。P24 的 final.log 同时保留通过和拒绝。未包含权重、完整环境、原始张量和每一份请求日志。完整度与第三方出处见[总表](../RESEARCH.md)。
