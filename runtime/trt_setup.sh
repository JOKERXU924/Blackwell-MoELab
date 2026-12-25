#!/usr/bin/env bash
# Dedicated environment only. Requires uv, Python 3.12 Linux x86-64 and OpenMPI.
set -euo pipefail
: "${TRT_ENV:?set TRT_ENV to a new directory}"
test ! -e "$TRT_ENV"
uv venv --python 3.12 "$TRT_ENV"
url="https://pypi.nvidia.com/tensorrt-llm/tensorrt_llm-1.0.0-cp312-cp312-linux_x86_64.whl#sha256=60f20d80450bfc0676e4a19fe53bbf54bf29359d65b6515a3a0fa7c95d9fc52b"
uv pip install --python "$TRT_ENV/bin/python" --index https://download.pytorch.org/whl/cu128 \
 --index-strategy unsafe-best-match "tensorrt-llm @ $url" "torch==2.7.1+cu128" \
 "torchvision==0.22.1+cu128" "optimum==1.26.1" "peft==0.16.0" "numpy==1.26.4" \
 "pyarrow==20.0.0" "transformers==4.53.1" "tensorrt==10.11.0.33"
