#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${DEVICE:-0} NVIDIA_TF32_OVERRIDE=0
ncu=${NCU:-ncu}
cd "${1:?Pass the output directory of reproduce.sh}"
d=$(mktemp -d profile-XXXXXXXX)
echo "$d"
mkdir "$d/tmp"
export TMPDIR="$PWD/$d/tmp"
for pair in 1:0 1:6 1:7 1:8 7:9 32:5 32:13 32:9 32:10 32:11;do
 m=${pair%:*}
 id=${pair#*:}
 mode=0
 if [[ $id == 10 || $id == 11 ]];then mode=1;fi
 "$ncu" --profile-from-start off --launch-count 1 --section SpeedOfLight --section Occupancy --section LaunchStats --section MemoryWorkloadAnalysis --csv --page details --log-file "$d/m${m}_b$id.csv" build/bench "$d" -3 "$mode" "$m" "$id"
done
