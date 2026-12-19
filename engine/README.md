# Qwen3-0.6B in C++17 and CUDA

[中文](README.zh-CN.md) · [Run report](RESULTS.md) · [Raw timings](results/r1/raw.csv) · [Reference errors](results/report/errors.csv)

A single-request FP32 inference engine for [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). The executable links CUDA Runtime, cuBLAS and OpenSSL. It reads token IDs directly. Python handles checkpoint conversion, optional tokenization, an independent Transformers reference and reporting. No vLLM installation is needed for this module.

## Prepare a separate environment

Use Linux x86-64, a free RTX 5090, the CUDA 12.8 toolkit with nvcc, CMake ≥3.22, a C++17 compiler, OpenSSL development headers, nvidia-smi, and Python 3.12. Reserve about 6 GiB of disk space after installing dependencies, plus room for subsequent run directories. Use a separate environment from the EP2 experiments. From the repository root run

```bash
cd engine
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
export MODEL="$(python -c 'import json; from huggingface_hub import snapshot_download; s=json.load(open("spec.json")); print(snapshot_download(s["repo"], revision=s["revision"], allow_patterns=list(s["files"])))')"
```

Alternatively set MODEL to the existing snapshot containing the seven files listed in [spec.json](spec.json). Their hashes and the modeling source hash are checked. Weights are not distributed.

## One command to build, test and benchmark

```bash
DEVICE=0 bash reproduce.sh
```

DEVICE is a physical GPU index in PCI bus order. The script exposes only that device, so the CLI inside the script sees CUDA device 0. Set CUDA_HOME if the toolkit is outside /usr/local/cuda-12.8. Keep the other GPU idle during measurement. A busy preflight or activity detected on another GPU stops the run. The first line prints a fresh output directory under runs/. The script exits on a failed check. Look for a final PASS line and [the same report layout](results/summary.csv). On the release host we used `DEVICE=1 taskset -c 52 bash reproduce.sh`.

The flow builds qwen3, bench and layers, exports QWFP32 v1 with a 64 MiB expanded block limit, verifies the output digest, checks corrupt input and termination, runs the independent reference and optimized path checks, then collects three rounds. To build only the C++ targets use

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc
cmake --build build -j3
```

## Generate text

Set RUN to the directory printed by the reproduction script. The following commands use a plain text prefix without a chat template. Set DEVICE to the same physical GPU, or use 0 with a single visible GPU.

```bash
export DEVICE=0
python tokens.py "$MODEL" --encode "The capital of France is" > "$RUN/input.json"
"$RUN/build/qwen3" "$RUN/export/weights.bin" "$DEVICE" prefix256 "$RUN/input.json" 16 > "$RUN/output.json"
python tokens.py "$MODEL" --decode "$RUN/output.json"
```

The native syntax is `qwen3 WEIGHTS DEVICE generate|prefix256 IDS_JSON MAX_NEW [OFFSET]` or `qwen3 WEIGHTS DEVICE trace PLAN NEW_DIRECTORY`. The greedy loop stops on IDs 151643 or 151645 or the requested limit. The final emitted token has not been fed back, so cached_tokens counts only committed inputs. The reference CLI chunks prompts by 128 and prefix256 by 1025. Benchmarks feed each measured prompt in one call. Offset changes RoPE positions independently of KV indices. The position limit is 40,960. This release tests lengths through 1025 rather than claiming exhaustive coverage.

## Execution and correctness

- [weights.cpp](weights.cpp) checks QWFP32 metadata, bounds, alignment, tensor names, shapes and digests. The shared LM head aliases the embedding. [model.cu](model.cu) implements embedding, RMSNorm, QKV, per-head Q/K normalization, RoPE, causal GQA, O, residuals, SwiGLU, final norm and logits. K and V are separate FP32 arrays with layout [28, capacity, 8, 128]. Each pair of query heads reads one KV head.
- [calls.hpp](calls.hpp) uses cuBLAS pedantic FP32 and alpha=1, beta=0. Logical row-major X[M,K] and W[N,K] produce Y=XWᵀ. The column-major call takes W first with transpose, then X untransposed, dimensions (N,M,K), leading dimensions (K,K,N). The QK and PV strided batches preserve the full packed KV head pitch even when a prefix is pruned. TF32 is disabled.
- sequence uses full attention. final fuses RoPE with KV writes, uses the [online attention kernel](attention.cuh) for at least 16 query rows and at most 128 total visible positions, and otherwise evaluates query tiles of up to 128 rows. prefix128 also skips wholly invisible future keys. prefix256 raises the tile ceiling to 256 for calls of at least 512 query rows. Tail tiles can overlap. Always use the same visible-key normalization for a row.
- [compare.py](compare.py) checks a fixed teacher-forced trajectory with CUDA eager Transformers, including masks, offsets, cache prefixes, full logits and intermediate tensors. Tensor bounds are taken from the original short FP32 tolerances in spec.json. [layers.cpp](layers.cpp) compares prefix256 against sequence on this trajectory, excluding materialized probabilities. [bench.cpp](bench.cpp) checks masked chunks and longer sequences against the native baseline. The four benchmark paths include the reference. The independent reference covers the short traces, not every long sequence. Previous CPU comparisons exceeded the strict thresholds. CPU equivalence is not claimed.
- [audit.py](audit.py) checks release coverage and [summarize.py](summarize.py) verifies the complete timing grid. Recompute without a GPU using `python audit.py results` and `python summarize.py results`. No weight or activation files are needed for these offline checks.

## Attribution

The engine is an independent implementation using NVIDIA CUDA and cuBLAS. Reference checks use [Transformers](https://github.com/huggingface/transformers), PyTorch, safetensors and the model publisher's checkpoint. The bundled [nlohmann/json 3.11.3](https://github.com/nlohmann/json/tree/v3.11.3) header retains its own [MIT license](vendor/LICENSE.MIT). See the repository [NOTICE](../NOTICE).
