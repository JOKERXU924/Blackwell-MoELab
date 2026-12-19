#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
cuda=${CUDA_HOME:-/usr/local/cuda-12.8}
py=${PYTHON:-python3}
model=$(realpath "${MODEL:?Set MODEL to the pinned Qwen3-0.6B snapshot}")
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${DEVICE:-0}
export HF_HUB_OFFLINE=1 NVIDIA_TF32_OVERRIDE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || exit 2
mkdir -p runs
d=$(mktemp -d "$root/runs/engine-XXXXXXXX")
echo "$d"
exec > >(tee "$d/run.log") 2>&1
{
 date -u +%FT%TZ
 cmake --version
 "$cuda/bin/nvcc" --version
 c++ --version
 grep -E '^Cpus_allowed_list' /proc/self/status
 sha256sum *.cu *.cpp *.hpp *.cuh *.py *.json CMakeLists.txt reproduce.sh vendor/json.hpp
} > "$d/environment.txt"
cmake -S . -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCUDAToolkit_ROOT="$cuda"
cmake --build "$d/build" -j3
"$py" stream_export.py --model-dir "$model" --output "$d/export"
w="$d/export/weights.bin"
echo "843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74  $w" | sha256sum -c -
bin="$d/build/qwen3"
echo invalid > "$d/bad.bin"
if "$bin" "$d/bad.bin" 0 generate eos-ids.json 1 2>"$d/rejected";then exit 1;fi
grep -q 'invalid QWFP32' "$d/rejected"
for path in generate prefix256;do
 "$bin" "$w" 0 "$path" eos-ids.json 4 | tee "$d/$path.json"
 grep -Fxq '{"cached_tokens":21,"generated_ids":[151645],"stop_reason":"eos"}' "$d/$path.json"
done
"$py" tokens.py "$model" --encode "The capital of France is" > "$d/prompt.json"
"$bin" "$w" 0 prefix256 "$d/prompt.json" 8 > "$d/completion.json"
"$py" tokens.py "$model" --decode "$d/completion.json"
"$py" -c 'import json; print(json.dumps([100+(733*i+17)%10000 for i in range(1025)]))' > "$d/long.json"
"$bin" "$w" 0 prefix256 "$d/long.json" 1 > "$d/long-result.json"
"$bin" "$w" 0 trace plan.json "$d/native"
grep -q '"stop_reason": "length"' "$d/native/results.json"
"$py" compare.py "$model" "$d/native" "$d/report" --device cuda:0
cp teachers.json "$d/"
cd "$d"
mkdir validation
build/layers "$w"
build/bench "$w" validation -2
 "$py" "$root/audit.py" .
echo 'Correctness passed'
unset CUBLAS_WORKSPACE_CONFIG
query=index,name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu
for round in 1 2 3;do
 mkdir "r$round"
 sleep 2
 nvidia-smi --query-gpu="$query" --format=csv,nounits >"r$round/before.csv"
 awk -F, 'NR>1 && $8+0>0{print "GPU busy";exit 1}' "r$round/before.csv"
 nvidia-smi --query-gpu="$query" --format=csv,nounits -lms 250 >"r$round/monitor.csv" &
 pid=$!
 trap 'kill "$pid" 2>/dev/null || true' EXIT
 build/bench "$w" "r$round" "$round"
 kill "$pid" || true
 wait "$pid" || true
 trap - EXIT
 nvidia-smi --query-gpu="$query" --format=csv,nounits >"r$round/after.csv"
 awk -F, -v gpu="$CUDA_VISIBLE_DEVICES" 'NR>1 && $1+0!=gpu && $8+0>0{print "Other GPU active";exit 1}' "r$round/monitor.csv"
done
"$py" "$root/summarize.py" .
echo "PASS $d"
