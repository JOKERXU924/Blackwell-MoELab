#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
weights=$(realpath "${WEIGHTS:?set WEIGHTS to QWFP32 weights.bin}")
policy=$(realpath operators/results/fp/policy.txt)
echo "843f712d5e052361026f7e13f59f498b6a964bd715ad52d688f5610928b40e74  $weights" | sha256sum -c -
export NVIDIA_TF32_OVERRIDE=0
dir=$(mktemp -d "$PWD/run-gate-XXXXXXXX")
cmake -S operators/model_gate -B "$dir/build" -DFINAL_MLP_ONLY=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$dir/build" -j3
cp engine/teachers.json "$dir"
cd "$dir"
build/gate "$weights" "$policy" 0 3 ordered.csv | tee ordered.log
grep -Eq '^custom launches 3388$' ordered.log
build/gate "$weights" "$policy" 0 4 ordered-times.csv
