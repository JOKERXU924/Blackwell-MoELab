# 请求隔离与 KV 生命周期

[English](README.md) · [实现](requests.cpp) · [压力测试](lifecycle.cpp) · [显存记录](results/stress.csv)

单个主机调度线程管理固定容量槽位，各槽共享只读 FP32 权重，独占 K/V 缓冲区，直接链接[原生引擎](../engine/README.zh-CN.md)。批次先校验所有输入，再按传入顺序串行推进。范围不含 continuous batching、批次事务回滚和多主机线程并发调用。

### 复现

沿用引擎的构建依赖和导出的 QWFP32 权重，另需 Linux awk 和 CUDA 12.8 Compute Sanitizer。在仓库根目录执行

```bash
DEVICE=0 WEIGHTS=/absolute/path/weights.bin bash kv/reproduce.sh
python3 -m unittest -v test_kv
```

第一条命令校验权重，构建程序并在 kv/runs/kv-XXXXXXXX 保存本次记录。固定种子 20261215，依次运行 1 轮冒烟、40 轮压力、独立 2 轮 memcheck，每阶段用 [awk](audit.awk) 核对资源。第二条命令离线复核随附记录，无需显卡。

### 状态和所有权

- Free → Created → Ready。每次操作校验请求 ID、槽号和代次。预填充和解码等待 logits 回到主机并核对长度后才提交。输入校验失败不改变请求。
- 正常结束进入 Completed，取消或失败进入 Cancelled 或 Failed。若写入后报错，保留上次提交长度用于核查，释放时丢弃请求，不尝试恢复部分写入的 KV。
- 主动释放或析构后所有权立即失效。Retiring → Free 需要异步快照消费者完成。每槽独立流先复制到页锁定内存，再记录 CUDA event。若事件记录失败则等待该流。继续推进活跃请求前需取走已有快照。回收后旧代次无法访问新请求。

### 实测 kv-Hmt6fDiR

[环境](results/environment.txt) · [压力日志](results/stress.txt) · [内存检查](results/sanitizer.txt)

单张 RTX 5090 上，548 次检查的末位全词表 logits 和已提交 KV 与逐请求独立执行的 SHA256 均一致。累计比较 83,260,928 个 FP32 logits 和 915,439,616 字节 KV。轮换阶段共替换 63 个请求，其中取消 22、注入失败 18、正常完成 23。126 次过期操作全部拒绝。独立 memcheck 报告 0 错误、0 字节泄漏。

40 轮排空后，所有者、待完成任务和逻辑分配均归零。槽池固定保留 3 × 24 × 229,376 字节，即 15.75 MiB，销毁时释放。采样时 CUDA 默认内存池保留量为零。各轮排空时整卡占用稳定在 2,907.25 MiB。首次采样 507.25 MiB，最后 511.25 MiB，残余 4 MiB 来源未确定。应用资源计数归零。结果仅覆盖本组测试。
