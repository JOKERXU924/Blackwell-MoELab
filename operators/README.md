# CUDA operator lab

[中文](README.zh-CN.md) · [Measurements and limits](RESULTS.md) · [Engine](../engine/README.md)

Reproduce a shape-level experiment on one RTX 5090. The operators run on synthetic matrices with dimensions and call counts from Qwen3-0.6B. **The engine stays on cuBLAS.** An optional teacher-forced replay exposes errors that isolated matrix tests miss.

### Run from the repository root

Use Linux, a C++17 compiler, CMake 3.22+, Python 3.10+ (standard library), CUDA 12.8 with cuBLAS and Compute Sanitizer, and nvidia-smi. The build targets SM120. Set CUDA_HOME if the toolkit is outside /usr/local/cuda-12.8. Keep all GPUs idle before starting. The script aborts on sampled contention. Set DEVICE to a single GPU index in PCI order.

```bash
# Offline audit of the bundled data including the rejected models
python3 -m unittest -v test_operators
# Fresh build, checks, sanitizer, calibration, three rounds, summaries
DEVICE=0 bash operators/reproduce.sh
# Replace the example name with the directory printed at completion
run=operators/runs/ops-XXXXXXXX
python3 operators/audit.py "$run"
```

Each run gets a new directory. CPU affinity in the published run was set with `taskset -c 52` on GPU 1. Choose an available local core. Clocks and timings can vary. Inspect r1–r3/monitor.csv before comparing runs.

### Optional model and profiler checks

Follow the [engine instructions](../engine/README.md) to export the pinned QWFP32 weights. The model check requires OpenSSL development headers and checks the weight digest. It builds an instrumented copy under runs/ and never changes the engine sources.

```bash
export WEIGHTS=/absolute/path/to/weights.bin
DEVICE=0 bash operators/model_gate/run.sh
DEVICE=0 bash operators/model_gate/run.sh "$PWD/$run/fp/policy.txt"
DEVICE=0 NCU=ncu bash operators/profile.sh "$PWD/$run"
python3 operators/profile_summary.py "$run/profile-XXXXXXXX"
```

The first replay tests the bundled policy, the second tests your own. The control must pass. A candidate exit code of 4 means rejection. The wrapper records that outcome and continues to the next diagnostic. Successful script completion alone does not qualify a backend. Profiling requires Nsight Compute counter access and is separate from timing.
