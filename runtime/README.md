# Native inference runtime · development branch

[Follow-up experiments, new modes and reproducibility](FOLLOWUP.md) · [中文复测](FOLLOWUP.zh-CN.md). The results below describe the initial implementation.

[中文与验收结果](README.zh-CN.md) · [Offline evidence](results/) · [Recorded failures](README.zh-CN.md#误差与回退)

This directory is independent of the v0.5.0 benchmark release. Use trusted local checkpoints and a private working directory. The C++ worker implements both forwards. Transformers runs in separate calibration and validation processes only.

## Build and verify

Run from the repository root on Linux x86-64 with CUDA 12.8 including cuBLAS, cuobjdump and Compute Sanitizer on PATH, CMake 3.22+, Python 3.12 and a C++17 compiler. Tested with torch 2.8.0 cu128, numpy 2.2.6, transformers 4.57.1, safetensors 0.8.0, tokenizers 0.22.2 and aiohttp 3.14.5. Use the Qwen/Qwen3-0.6B snapshot from [spec.json](../engine/spec.json) and allenai/OLMoE-1B-7B-0924-Instruct revision 7f1c97f440f06ce36705e4f2b843edb5925f4498.

```bash
export QWEN_DIR=/models/qwen3 OLMOE_DIR=/models/olmoe
CUDA_VISIBLE_DEVICES=1 GPU_PAIR=0,1 bash runtime/verify.sh
python runtime/review.py
```

The script writes private run directories, including tensor-derived metrics. Omit GPU_PAIR to skip cold GPU failover and local NCCL. Setting QUANT=1 additionally calibrates W4, checks full-model quantization against FP32 and a quantized reference, and exits 4 on numerical rejection. Use a non-optimized Python interpreter with assertions enabled. The offline reviewer checks the bundled evidence, independently of new runs.

## Worker and console

```bash
read -rs -p 'Private key, 24+ characters ' MOELAB_ADMIN_KEY
export MOELAB_ADMIN_KEY
python runtime/control.py --db runtime.sqlite --devices 0,1 -- build/dynamic "$QWEN_DIR" fp32 256 16 64 8 32
```

Connect to http://127.0.0.1:19545 using the same key. The devices option explicitly overrides CUDA_VISIBLE_DEVICES and rotates GPUs after worker failure. Omit it for single GPU operation. Choose a different database for each model or binary. API routes require a Bearer key. POST /tokenize accepts a text field or a tokens array. POST /jobs takes id, tokens, max_tokens, optional draft (0–8), offset and ignore_eos. GET or DELETE /jobs/{id} reads or cancels. GET /state returns telemetry. The console can load a local JSON integer matrix indexed by layer then expert. Raw text uses no conversation template. The console uses polling and does not expose an OpenAI endpoint.

Direct worker arguments are checkpoint, mode, page count, page size in tokens, row budget, active slots, prefill chunk. One JSON object per line follows the initial state.

```jsonl
{"op":"submit","id":"demo","tokens":[17,15,14499,404,253],"max_tokens":2,"draft":5}
{"op":"tick"}
{"op":"tick"}
{"op":"state"}
```

Only trusted local diagnostics may enable trace or MOELAB_AUDIT. They write raw activations or KV to disk. The control plane strips the audit variable. Treat the database, WAL, logs and all dumps as private. Use private directories for experiments. Session replay reprocesses committed token IDs. It does not restore live GPU state. One process owns a database via flock. This is local recovery only.

## Optional paths

* Run `WEIGHTS=/models/weights.bin bash runtime/gate.sh` with the existing QWFP32 export and OpenSSL development files for the final-layer MLP experiment. Full policy rejection is preserved. The old engine still defaults to cuBLAS.
* Export TRT_ENV pointing to a new isolated directory. With uv, OpenMPI and Python 3.12, run `bash runtime/trt_setup.sh` and `python runtime/trt_check.py "$QWEN_DIR"`. The measured environment is in [trt-environment.txt](results/trt-environment.txt). It used SHA256-checked wheels and PyArrow 20.0.0. The consolidated setup script has not been exercised from a clean external network. TensorRT-LLM 1.0.0 uses a version-specific engine import. The worker batches queued requests synchronously. Cancellation cannot interrupt an already dispatched batch. No n-gram or offset support for this adapter. A four-token greedy match is a smoke test only.
* Cross-host transport needs one active IB HCA per host, CUDA-aware NCCL and one rank per host. Use the following on each trusted host with distinct NODE_RANK values 0 and 1 and the same MASTER_ADDR. Set MOELAB_HCA to the local device and port. This test remains blocked on the lab hardware.

```bash
CUDA_VISIBLE_DEVICES=0 MOELAB_HCA=mlx5_0:1 python -m torch.distributed.run \
  --nnodes=2 --nproc-per-node=1 --node-rank="$NODE_RANK" \
  --master-addr="$MASTER_ADDR" --master-port=29500 runtime/transport.py "$QWEN_DIR" --rdma
```

Both ranks check the checkpoint hashes. The IB path requires different boot identities and checks port counters. Inspect the NCCL logs and isolate other network traffic before attributing counter changes. Each side stages data through host memory between the C++ worker and its NCCL process. No GPUDirect claim.

## Attribution

Project code is under Apache-2.0. The runtime includes the existing generated Qwen frequency table and uses the repository's [vendored nlohmann JSON](../engine/vendor/json.hpp) under its original MIT notice. CUDA, cuBLAS, PyTorch, Transformers, tokenizers, safetensors, aiohttp, NCCL and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/tree/v1.0.0) are external dependencies. Weights, executables, environment packages and proprietary runtime components are excluded. The W4 experiments implement activation-aware scaling and block-local Hessian error feedback with a project-specific file layout.
