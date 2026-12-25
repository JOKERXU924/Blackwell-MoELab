#!/usr/bin/env bash
set -euo pipefail
: "${TRT_ENV:?set TRT_ENV to the isolated TRT environment}"
export VIRTUAL_ENV=$(realpath "$TRT_ENV")
export PATH="$VIRTUAL_ENV/bin:$PATH"
unset PYTHONPATH DISPLAY
export LD_LIBRARY_PATH="$(python -c 'import sys;print(sys.base_prefix)')/lib:$VIRTUAL_ENV/lib/python3.12/site-packages/tensorrt_libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
target=trt_worker.py
if [[ ${1:-} == --matrix ]]; then shift;target=trt_matrix.py;fi
exec python "$(dirname "$0")/$target" "$@"
