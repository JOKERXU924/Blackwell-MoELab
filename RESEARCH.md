# Blackwell-MoELab · 研究证据与交接 / Evidence map

[v0.5.0 通用基准工具](benchmark/README.zh-CN.md) · [New measurements and invalid pilot](benchmark/RESULTS.md)

[离线索引](research/index.html) · [中文复测](research/README.zh-CN.md) · [Reproduction](research/README.md) · [文件摘要](research/manifest.csv)

公开标签覆盖 [EP2](README.md)、[原生引擎](engine/README.md) 和 [算子实验室](operators/README.md)。[v0.4.0](RELEASE_AUDIT.md) 新增 [P04 KV 生命周期](kv/README.zh-CN.md)、P08、P11、P15 夹具及历史资料。离线审计不等于在新环境中复现全部系统。表中“历史”表示沿用已有记录。Archived sources and historical observations are labeled separately from executable reproductions.

|阶段 / Phase|范围与证据 / Evidence|状态与限制 / Scope|
|---|---|---|
|早期原型|[缓存与预取](research/history/p00/paper/tables/extended.csv) · [Phase 2](research/history/p00/results/phase2/historical.csv)|历史。早期模型、模拟与后续真实服务分开使用|
|P01–03|[环境、权重和前向](engine/README.zh-CN.md) · [原生结果](engine/RESULTS.md)|相关能力并入引擎，未独立重建早期环境|
|P04|[槽位与释放](kv/README.zh-CN.md)|此前 40 轮验证。固定槽位，串行批次|
|P05–07|[算子对照](operators/RESULTS.md) · [投影与 attention](research/history/p07/results/ablation.csv)|117 个元素超差的候选继续拒绝|
|P08|[子进程 RSS](research/exports/results/rss.csv) · [整文件比对](research/exports/results/file_sha256.csv)|本轮复测。8 次导出加原参考|
|P09–10|[服务](research/history/p09/summary.csv) · [Worker](research/history/p10/workers.json)|历史。注册和实际调用分别核对|
|P11|[逐阶段](research/experts/results/stages.jsonl) · [全层](research/experts/results/all_diff.json)|本轮单卡 BF16 复测。限固定轨迹|
|P12|[通信](research/history/p12/communication.csv) · [服务](research/history/p12/service.csv)|历史。调用次数不能替代实测耗时|
|P13–14|[传输](research/history/p13/transfers.jsonl) · [调度](research/history/p14/invariants.csv)|历史。同机两卡，96 条正式请求各一次 UCX DONE、16 MiB、31 次单 token 调度、一次释放。未外推跨机|
|P15|[质量](research/history/p15/quality.csv) · [语料](research/history/p15/source/corpus.txt) · [显存](research/history/p15/memory.csv) · [新夹具](research/experts/results/fixture.txt)|历史整模，组宽 64 的 846 个目标 KL 0.007868，PPL 比 1.00316，35 个 top-1 差异。独立进程峰值 14250 → 8522 MiB。两种长度均变慢，延迟优先保留 BF16。仅六项 W8A16 夹具本轮复测|
|P16|[接受成本](research/history/p16/cost.csv) · [分叉](research/history/p16/greedy.csv) · [逐行](research/history/p16/rowcheck.csv)|历史。保留 boundary 与 short 分叉。MiMo MTP 与 OLMoE n-gram 独立|
|P17–18|[运行索引](research/history/p17/runs.csv) · [服务](research/history/p17/service.csv) · [复审](research/history/p18/quality_audit.csv)|历史。open 与 closed 分开。保留 TP 等超差记录，原始路径相对历史实验目录|
|P19–20|[数值冲突](research/history/p19/check.tNnecDlg/conflicts.csv) · [拒绝项](research/history/p20/run.dSU3SP4S/rejected.csv)|历史。CPU 与 GPU 不默认逐位相同|
|P21–24|[QKV](research/history/p21/fullqkv.csv) · [传输释放](research/history/p22/proof.csv) · [对齐](research/history/p23/quality.csv) · [门槛](research/history/p24/final.log)|历史。legacy、tp、epnative、exact、cpu、apc 等原拒绝项全部保留|
|P25–27|[PD 修复](research/history/p25/verified.csv) · [双卡](research/history/p26/ep.csv) · [投影](research/history/p27/times.csv)|历史。拒绝率、成功率与 goodput 分开|
|P28–29|[首分叉](research/history/p28/live.csv) · [SLO](research/history/p29/slo.csv)|历史。各组负载分别检查|
|P30–31|[稳定归约](research/history/p30/service.csv) · [到达计划](research/history/p31/arrival_gate.csv)|历史。固定调度重放不能替代实时服务|
|P32–33|[容量](research/history/p32/capacity.csv) · [各档位](research/history/p33/points.csv) · [双轨重放](research/history/p33/replay.csv)|历史。local 确认 15 req/s 达标 300/300，16 req/s 降至 93/300。两条重放各 0/150 分叉。仅适用原请求流与 SLO|

## 交接边界 / Attribution

- 历史代码只供追溯。目录保留原有相对路径假设，部分依赖未打包。不要在已有运行目录直接执行历史脚本。离线检查入口为仓库根目录的 `python -m unittest -v`。
- [vLLM 0.11.0](https://github.com/vllm-project/vllm/tree/v0.11.0) 提供加载、调度、Paged KV、原生路由和推测机制。插件、kernel、观测、网关和实验脚本是项目扩展。[NIXL](https://github.com/ai-dynamo/nixl)、UCX、NCCL 是上游通信设施。[Triton grouped GEMM 教程](https://github.com/triton-lang/triton/blob/v3.4.0/python/tutorials/08-grouped-gemm.py) 提供分组计算参考。相关第三方声明见 [NOTICE](NOTICE) 和[许可说明](RELEASE_AUDIT.md)。
- 模型、依赖、第三方文件保留各自许可。权重、原始激活和完整历史包未发布。The historical sources are reference material with original dependencies and licensing boundaries.
