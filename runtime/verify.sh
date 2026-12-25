#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${QWEN_DIR:?set QWEN_DIR}" "${OLMOE_DIR:?set OLMOE_DIR}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
unset MOELAB_AUDIT PYTHONOPTIMIZE
umask 077
out=$(mktemp -d "$PWD/run-XXXXXXXX")
echo "$out"
exec > >(tee "$out/verify.log") 2>&1
cmake -S runtime -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
build/fp8test
cuobjdump --dump-sass build/dynamic | grep -i 'QMMA.*E4M3' > "$out/instructions.txt"
python runtime/check.py "$QWEN_DIR" --out "$out/Q.json"
python runtime/check.py "$OLMOE_DIR" --out "$out/O.json"
MOELAB_TEST_FAILOVER="${GPU_PAIR:-}" python runtime/stress.py "$QWEN_DIR"
python runtime/smoke.py "$QWEN_DIR" long
python runtime/smoke.py "$OLMOE_DIR"
if [[ -n "${GPU_PAIR:-}" ]]; then
    CUDA_VISIBLE_DEVICES="$GPU_PAIR" python -m torch.distributed.run --standalone --nproc-per-node 2 runtime/transport.py "$QWEN_DIR"
fi
printf '%s\n' '{"op":"submit","id":"x","tokens":[17,15,14499,404,253],"max_tokens":2}' '{"op":"tick"}' '{"op":"tick"}' > "$out/input"
compute-sanitizer --tool memcheck --leak-check full --error-exitcode 83 --log-file "$out/memcheck.log" build/dynamic "$QWEN_DIR" w8a8 32 4 16 3 8 < "$out/input"
python runtime/audit.py "$QWEN_DIR" "$out/projections.json"
if [[ ${QUANT:-0} == 1 ]]; then
    python runtime/drift.py "$QWEN_DIR" "$out/drift.json"
    python runtime/quantize.py "$QWEN_DIR" "$out/w4"
    failed=0
    for mode in w8a8 awq gptq; do
        dir="$out/w4"
        if [[ $mode == w8a8 ]]; then dir="$QWEN_DIR"; fi
        for ref in fp32 same; do
            flags=()
            if [[ $ref == same ]]; then flags+=(--same-format); fi
            python runtime/check.py "$dir" --mode "$mode" --out "$out/$mode.$ref.json" "${flags[@]}" || {
                rc=$?
                if [[ $rc != 4 ]]; then exit "$rc"; fi
                echo "REJECTED $mode reference=$ref"
                failed=4
            }
        done
    done
    exit "$failed"
fi
