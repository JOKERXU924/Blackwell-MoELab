#!/usr/bin/env bash
# Run from a clean checkout. No public network or service required.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${QWEN_DIR:?}" "${W4_DIR:?}"
unset PYTHONOPTIMIZE MOELAB_AUDIT MOELAB_W4_UNPACK
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export NVIDIA_TF32_OVERRIDE=0
umask 077
out=${REPORT_DIR:-$(mktemp -d "$PWD/run-validate-XXXXXXXX")}
mkdir -p "$out"
echo "$out"
if [[ ${SKIP_BUILD:-0} != 1 ]];then
  bash runtime/consistent.sh
  cmake -S runtime -B build -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j2
fi
rc=0
for mode in fp8ref fp8tc fp8mlp awq gptq;do
  root=$QWEN_DIR
  policies=auto
  if [[ $mode == awq || $mode == gptq ]];then root=$W4_DIR; policies="auto force off";fi
  for policy in $policies;do
    MOELAB_W4=$policy python runtime/check.py "$root" --binary consistent/dynamic --mode "$mode" --same-format --out "$out/$mode.$policy.json" || rc=1
  done
done
printf '%s\n' '{"op":"submit","id":"x","tokens":[17,15,14499,404,253],"max_tokens":2}' '{"op":"tick"}' '{"op":"tick"}' >"$out/input"
for mode in awq gptq fp8tc fp8mlp fp8ref;do
  root=$QWEN_DIR
  if [[ $mode == awq || $mode == gptq ]];then root=$W4_DIR;fi
  MOELAB_W4=force compute-sanitizer --tool memcheck --leak-check full --error-exitcode 83 --log-file "$out/$mode.san" consistent/dynamic "$root" "$mode" 32 4 16 3 8 <"$out/input" >"$out/$mode.stream" || rc=1
  tail -2 "$out/$mode.san"
done
exit "$rc"
