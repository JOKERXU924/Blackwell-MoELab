#!/usr/bin/env bash
set -euo pipefail
weights=$(realpath "${WEIGHTS:?Set WEIGHTS to the exported engine weights.bin}")
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda-12.8}
export CUDA_VISIBLE_DEVICES=${DEVICE:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || exit 2
mkdir -p runs
d=$(mktemp -d "$PWD/runs/kv-XXXXXXXX")
echo "$d"
{
  date -u +%FT%TZ
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,name,driver_version --format=csv
  "$cuda/bin/nvcc" --version
  sha256sum *.cpp *.hpp *.awk *.sh CMakeLists.txt ../engine/{model.cu,model.hpp,weights.cpp,CMakeLists.txt}
  sha256sum < "$weights"
} > "$d/environment.txt"
grep -Fxq '843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74  -' "$d/environment.txt"
cmake -S . -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCUDAToolkit_ROOT="$cuda"
cmake --build "$d/build" --target lifecycle -j3
run() {
  local label=$1 rounds=$2
  shift 2
  "$@" "$d/build/lifecycle" "$weights" 0 "$rounds" 20261215 "$d/$label.csv" | tee "$d/$label.txt"
  awk -v rounds="$rounds" -f audit.awk "$d/$label.csv"
}
run smoke 1
run stress 40
run memcheck 2 "$cuda/bin/compute-sanitizer" --tool memcheck --leak-check full --padding 32 --track-stream-ordered-races all --error-exitcode 86 --log-file "$d/sanitizer.txt"
grep -F 'ERROR SUMMARY: 0 errors' "$d/sanitizer.txt"
echo "PASS $d"
