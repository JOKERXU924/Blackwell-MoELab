#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
lib=$(python -c 'import torch;print(torch.__path__[0])')
cmake -S runtime -B consistent -DCMAKE_BUILD_TYPE=Release -DATEN_ROOT="$lib"
cmake --build consistent -j3
