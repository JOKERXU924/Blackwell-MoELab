#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
d=$(mktemp -d "$PWD/runs/experts-XXXXXXXX")
echo "$d"
export CUDA_VISIBLE_DEVICES=${DEVICE:-0} CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
mkdir "$d/raw"
cp limits.json "$d/"
for n in 5 17 65; do ln -s "$(realpath "${CAPTURES:?set CAPTURES}/capture$n.pt")" "$d/raw/"; done
src=$PWD
cd "$d"
sha256sum raw/*.pt > captures.sha256
python3 "$src/layer.py" | tee layer.txt
python3 "$src/fixture.py" | tee fixture.txt
