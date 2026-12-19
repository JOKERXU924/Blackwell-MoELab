# CUDA 算子实验室

[English](README.md) · [实测结果与限制](RESULTS.md) · [推理引擎](../engine/README.zh-CN.md)

本实验从 Qwen3-0.6B 提取矩阵形状和调用次数，用合成矩阵在单张 RTX 5090 上比较各实现。**引擎仍使用 cuBLAS。** 可选的整模重放使用真实权重，能发现孤立矩阵检查遗漏的误差。

### 从仓库根目录运行

需要 Linux、C++17、CMake 3.22+、Python 3.10+ 标准库、CUDA 12.8 含 cuBLAS 与 Compute Sanitizer，以及 nvidia-smi。默认编译 SM120，工具链位置可通过 CUDA_HOME 覆盖。开始前请让所有 GPU 空闲，脚本检测到采样期间的竞争会中止。DEVICE 为 PCI 顺序下的单卡编号。

```bash
# 无 GPU 也能复核随仓库提供的测量和整模拒绝记录
python3 -m unittest -v test_operators
# 一键构建、正确性和内存检查、校准、三轮正式测速及汇总
DEVICE=0 bash operators/reproduce.sh
# 将示例目录换成脚本打印的本次目录
run=operators/runs/ops-XXXXXXXX
python3 operators/audit.py "$run"
```

每次运行独立建目录。发布数据用 GPU 1 和 `taskset -c 52` 绑定 CPU 核心。复测时按本机拓扑选核心，比较时结合各轮 monitor.csv 核对频率与负载。

### 可选整模重放和性能分析

按[引擎说明](../engine/README.zh-CN.md)导出指定版本的 QWFP32 权重，安装 OpenSSL 开发头文件。脚本校验权重 SHA256，只在构建目录内给引擎副本插入算子选择逻辑。

```bash
export WEIGHTS=/absolute/path/to/weights.bin
DEVICE=0 bash operators/model_gate/run.sh
DEVICE=0 bash operators/model_gate/run.sh "$PWD/$run/fp/policy.txt"
DEVICE=0 NCU=ncu bash operators/profile.sh "$PWD/$run"
python3 operators/profile_summary.py "$run/profile-XXXXXXXX"
```

前两条重放命令分别验证随附策略和本次生成的策略。对照组必须通过。候选程序返回 4 表示超差，外层脚本记录拒绝后继续诊断。脚本正常结束并不代表候选通过。Nsight Compute 需要计数器访问权限，其采样不计入正式时间。
