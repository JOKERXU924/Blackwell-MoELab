#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
cuda=${CUDA_HOME:-/usr/local/cuda-12.8}
weights=$(realpath "${WEIGHTS:?Set WEIGHTS to engine QWFP32 weights.bin}")
policy=$(realpath "${1:-results/fp/policy.txt}")
echo "843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74  $weights"|sha256sum -c -
export CUDA_VISIBLE_DEVICES=${DEVICE:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID NVIDIA_TF32_OVERRIDE=0
mkdir -p runs
d=$(mktemp -d "$root/runs/gate-XXXXXXXX")
echo "$d"
cmake -S model_gate -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCUDAToolkit_ROOT="$cuda"
cmake --build "$d/build" -j3
cp ../engine/teachers.json "$d/"
cd "$d"
sha256sum < "$policy" >policy.sha256
build/gate "$weights" "$policy" 0 2 control.csv
for name in fp_candidate wmma_diagnostic; do
 mode=1
 if [[ $name == wmma_diagnostic ]];then mode=11;fi
 rc=0
 build/gate "$weights" "$policy" 0 "$mode" "$name.csv" || rc=$?
 case $rc in
  0) echo "$name within bounds";;
  4) echo "$name rejected by strict FP32 gate, keeping cuBLAS";;
  *) exit "$rc";;
 esac
done
