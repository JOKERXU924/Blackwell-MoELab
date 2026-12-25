#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${QWEN_DIR:?}" "${OLMOE_DIR:?}" "${WEIGHTS:?}" "${GPU_PAIR:?}" "${TRT_ENV:?}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
unset MOELAB_AUDIT PYTHONOPTIMIZE MOELAB_W4 MOELAB_W4_UNPACK
umask 077
out=$(mktemp -d "$PWD/run-suite-XXXXXXXX")
echo "$out"
if [[ -z ${W4_DIR:-} ]];then
    export W4_DIR="$out/w4"
    python runtime/quantize.py "$QWEN_DIR" "$W4_DIR"
fi
REPORT_DIR="$out/checks" bash runtime/validate.sh
python runtime/check.py "$QWEN_DIR" --out "$out/vanilla-q.json"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python runtime/check.py "$OLMOE_DIR" --out "$out/vanilla-o.json"
python runtime/tokens.py "$QWEN_DIR" "$out/quality"
python runtime/browser_test.py "$QWEN_DIR" "$OLMOE_DIR"
python runtime/soak.py "$QWEN_DIR" 300 | tee "$out/soak.txt"
QUALITY_ONLY=1 python runtime/measure.py "$QWEN_DIR" "$W4_DIR" "$out/quality" consistent/dynamic fp32 fp8tc fp8mlp fp8ref awq-auto gptq-auto
bash runtime/trt.sh --matrix "$QWEN_DIR" "$out/quality" probe
python runtime/trt_compare.py "$QWEN_DIR" "$out/quality"
bash runtime/trt.sh --matrix "$QWEN_DIR" "$out/quality"
bash runtime/ordered.sh
NVIDIA_TF32_OVERRIDE=0 python runtime/latency.py "$QWEN_DIR" "$W4_DIR" "$out/quality"
