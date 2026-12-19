#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
cuda=${CUDA_HOME:-/usr/local/cuda-12.8}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${DEVICE:-0} NVIDIA_TF32_OVERRIDE=0
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]] || exit 2
mkdir -p runs
d=$(mktemp -d "$root/runs/ops-XXXXXXXX")
echo "$d"
cp shapes.csv "$d/"
echo '0034f48a215438a3be4f1101b06238f865bf7473b06a4233f1172141488a0ff0  shapes.csv' | sha256sum -c -
{
 date -u +%FT%TZ
 cmake --version
 "$cuda/bin/nvcc" --version
 grep '^Cpus_allowed_list' /proc/self/status
 sha256sum CMakeLists.txt *.cu *.cuh *.hpp *.py *.sh shapes.csv
} > "$d/environment.txt"
cmake -S . -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCUDAToolkit_ROOT="$cuda"
cmake --build "$d/build" -j2
cd "$d"
query=index,name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,memory.used,utilization.gpu
for mode in 0 1;do
 precision=fp
 if ((mode));then precision=mixed;fi
 mkdir -p "$precision/check"
 build/bench "$precision/check" -1 "$mode"
 for tool in memcheck synccheck racecheck initcheck;do
  t=$precision/$tool
  mkdir "$t"
  "$cuda/bin/compute-sanitizer" --tool "$tool" --error-exitcode 55 --log-file "$t/log.txt" build/bench "$t" -2 "$mode"
  tail -2 "$t/log.txt"
 done
 for i in 0 1 2 3;do
  r="$precision/r$i"
  mkdir "$r"
  sleep 2
  nvidia-smi --query-gpu="$query" --format=csv,nounits > "$r/before.csv"
  awk -F, 'NR>1 && $9+0>0{print "GPU busy";exit 1}' "$r/before.csv"
  nvidia-smi --query-gpu="$query" --format=csv,nounits -lms 150 > "$r/monitor.csv" &
  pid=$!
  trap 'kill "$pid" 2>/dev/null || true' EXIT
  build/bench "$r" "$i" "$mode"
  kill "$pid" || true
  wait "$pid" || true
  trap - EXIT
  nvidia-smi --query-gpu="$query" --format=csv,nounits > "$r/after.csv"
  awk -F, -v gpu="$CUDA_VISIBLE_DEVICES" 'NR>1 && $1+0!=gpu && $9+0>0{print "Other GPU active";exit 1}' "$r/monitor.csv"
  if ((i==0));then python3 "$root/freeze.py" "$precision";fi
 done
 python3 "$root/stats.py" "$precision"
done
echo "PASS $d"
