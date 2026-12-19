# CUDA operator results · 算子复测

[Run](README.md) · [复现步骤](README.zh-CN.md) · [Environment and source hashes](results/environment.txt) · [GPU sample](results/fp/r1/before.csv)

RTX 5090, GPU 1, CUDA 12.8.93, driver 580.105.08, CPU 52. Run IDs `ops-KmkRNRZJ`, `profile-ngJ11suJ`, `gate-jYksRoM2`. The directories below results/ contain the recorded data, with the gate under model_gate/.

**Keep cuBLAS in the engine.** The frozen FP32 choices reduce estimated projection and attention time on this trace, but fail strict model replay. No end-to-end speedup is claimed.

**引擎保留 cuBLAS。** FP32 策略在这组算子上有收益，整模重放仍有超差。下表为各形状独立测量后的估算，不能当作端到端加速。

## Operator time · 算子时间

|Policy / 策略|Wins / losses / library ties 胜 / 负 / 沿用库|Arithmetic 算术|Geometric 几何|Weighted total 总耗时比|
|---|---:|---:|---:|---:|
|[FP32 frozen](results/fp/aggregate.csv)|14 / 0 / 25|1.148|1.126|1.249|
|FP32 small4 where M ≤ 32 and eligible|10 / 7 / 22|1.046|1.013|1.059|
|[FP16 inputs, FP32 accumulate/output, frozen](results/mixed/aggregate.csv)|0 / 0 / 39|1.000|1.000|1.000|
|WMMA on all eligible projections|0 / 23 / 16|0.513|0.342|0.171|

Each ratio is same-precision cuBLAS time divided by candidate time. Per shape, take the median of 90 CUDA-event samples divided by launches per sample. Arithmetic and geometric means cover all 39 shapes. Weighted total divides the sum of frequency × library median by the corresponding candidate sum. Only 32 model shapes carry weight. The separate freq_mean column averages ratios by frequency. Fallback reuses the library sample. Dispatch overhead is excluded.

每项比值为同精度库时间除以候选时间。每形状取 90 个事件样本的单次调用中位数，算术和几何均值纳入全部 39 项。总耗时比先分别对两组耗时按调用次数求和再相除，仅 32 个模型形状有权重。freq_mean 则直接加权每项比值。回退复用原库样本，未计调度开销。

- [FP32](results/fp/dispatch.csv) · [Mixed](results/mixed/dispatch.csv) · [All FP32 trials](results/fp/stats.csv) · [All mixed trials](results/mixed/stats.csv)
- FP32 wins 11/32 model, 1/3 edge, 2/4 holdout. At M=1, N=2048, K=1024, small4 takes 4.309 μs vs 6.168 μs for cuBLAS. 真实模型、边界和留出集分别有 11、1、2 项胜出。
- [Nsight Compute](results/profile.csv) at N=2048, K=1024. At M=1 warp → vec4, DRAM throughput rises from 49.08% to 51.73% and registers/thread from 35 to 38. At M=32 halfblas → WMMA, SM throughput falls from 7.48% to 4.34%. 独立采集的计数器仅辅助解释，不参与正式计时或选择。

## Protocol · 实验设计

[Shapes](shapes.csv) use element strides. For row-major X[M,K] × W[N,K]ᵀ, cuBLAS sees column-major Yᵀ with m=N, n=M, k=K and op(T,N) on W then X. Alpha 1, beta 0, TF32 off, no fusion. The mixed run reuses dimensions with FP16 operands and FP32 accumulation/output. Sixteen batched attention shapes stay in cuBLAS.

步长以元素为单位。行主序投影按转置结果交给列主序 cuBLAS，先传 W 再传 X。两条路径分别用同精度库对照，关闭 TF32，无融合。混合精度仅改变输入为 FP16。16 个批量注意力形状保留库实现。

1. [FP32 checks](results/fp/check/check.csv) and [mixed checks](results/mixed/check/check.csv) cover 1,272 cases, including eight padded/offset cases per precision. Exact grid and alternating ±1024 tests require equality. Random inputs in [−1,1] use 0.0003 + 0.0001 × |reference|. All pass. Compute Sanitizer memcheck, racecheck, initcheck and synccheck each report zero errors on the padded subset for both precisions. 两条路径共 1,272 项通过，包含补齐和偏移测试。八次工具检查只覆盖边界子集。
2. Seven warmups, resident buffers, no cache flush. [Calibration](results/fp/r0/raw.csv) uses 11 × 5 calls, excludes holdouts, and requires ≥1.05× to replace the library. [Freeze](freeze.py) transfers a compatible neighbor to each holdout before timing. 校准仅用 35 项，留出形状按 K 对齐类别和尺寸选择邻近策略，正式测量前冻结。
3. Fresh processes for r1–r3, 30 × 20 calls per pair per round. [FP32 example](results/fp/r1/raw.csv) · [Mixed example](results/mixed/r1/raw.csv). CUDA events and synchronized host wall time exclude build, allocation and input setup. 23,850 FP32 and 5,580 mixed samples. [Dispatch](stats.py) vetoes any frozen replacement that loses a round. No veto occurred here. 三轮独立进程共 29,430 个正式样本，分别记录 GPU 事件及等待完成的主机时间，排除构建、分配和输入准备。任一轮退化则回退，本次冻结策略与复核结果一致。

## Teacher-forced replay · 固定轨迹整模回归

[Inputs](../engine/teachers.json) · [Tolerance code](model_gate/regression.cpp) · [Launch counts](results/model_gate/gate.txt)

|Path / 路径|Custom calls 自研调用|Outside tolerance 超差元素|Max absolute logit error|Last-position top-1 differences|
|---|---:|---:|---:|---:|
|[cuBLAS control](results/model_gate/control.csv)|0|0|0|0/19|
|[FP32 candidate](results/model_gate/fp_candidate.csv)|3,388|117|0.0000219345|0/19|
|[Forced WMMA diagnostic](results/model_gate/wmma_diagnostic.csv)|3,743|69,171,531|0.0233402|0/19|

Each path compares 19,779 tensors (95,866,304 elements) with the same native engine on cuBLAS. The first FP32 violation in log order is teacher_007_p0, start 0, layer23.input_norm. This localizes the first threshold crossing, not its cause. Forced WMMA applies to every single-batch TN projection for diagnosis against FP32 bounds. The mixed policy actually selects the library throughout.

每条路径以原生 cuBLAS 引擎为参考，对比 19,779 个张量、95,866,304 个元素。FP32 首次越界位于 teacher_007_p0 首段的 layer23.input_norm，根因仍待定位。末位 top-1 全部一致仍不能通过张量验收。WMMA 强制替换所有单批 TN 投影，仅用于按 FP32 阈值诊断，实际混合精度策略全部选择库实现。
