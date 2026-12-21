#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=$PWD
mkdir -p runs
d=$(mktemp -d "$src/runs/full-XXXXXXXX")
echo "$d"
export DEVICE=${DEVICE:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$DEVICE VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_HOST_IP=127.0.0.1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
export OLMOE=$(realpath "${OLMOE:?absolute OLMoE snapshot}")
test -f "$OLMOE/model.safetensors.index.json"
mkdir "$d/raw"
cp -r src pyproject.toml limits.json inputs.json "$d/"
cd "$d"
u=${UV:-uv}
"$u" build --wheel
"$u" pip install --no-deps --python "$(command -v python3)" --target installed dist/*.whl
export PYTHONPATH="$d/installed:$src"
export VLLM_PLUGINS=lora_filesystem_resolver,moelab_grouped
python3 -c 'import torch,triton,vllm;print(torch.__version__,triton.__version__,vllm.__version__);assert vllm.__version__=="0.11.0"' | tee versions.txt
MOELAB_MODE=native python3 "$src/engine.py" native >native.log 2>&1
CAPTURES="$d/raw" bash "$src/replay.sh" | tee layers.txt
for mode in one all; do
  MOELAB_MODE=$mode python3 "$src/engine.py" "$mode" >"$mode.log" 2>&1
  python3 "$src/compare.py" "$mode" | tee "$mode.txt"
done
