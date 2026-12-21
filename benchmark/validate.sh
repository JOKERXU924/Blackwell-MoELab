#!/usr/bin/env bash
# Optional reproduction on a dedicated CUDA device. Uses the installed CLI.
set -euo pipefail
cd "$(dirname "$0")"
: "${MODEL_DIR:?Absolute path to pinned Qwen3-0.6B}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${DEVICE:-0}
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 OMP_NUM_THREADS=4
port=${PORT:-19653}
[[ $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ && $port =~ ^[0-9]+$ ]]
base=http://127.0.0.1:$port
unset MOELAB_API_KEY
mkdir -p runs
out=$(mktemp -d "$PWD/runs/validation-XXXXXXXX")
echo "$out"
python - "$MODEL_DIR" <<'PY'
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
for name,expected in json.load(open("../engine/spec.json"))["files"].items():
    h=hashlib.sha256()
    with (root/name).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    if h.hexdigest()!=expected:
        raise ValueError(name)
PY
python - "$port" <<'PY'
import socket,sys
with socket.socket() as s:
    s.bind(("127.0.0.1",int(sys.argv[1])))
PY
gpu_state(){
  nvidia-smi --query-gpu=index,name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used,utilization.gpu --format=csv
}
gpu_state > "$out/before.csv"
for i in 1 2 3; do
  moelab-bench gpu --config examples/gpu.json --out "$out/gpu$i" > "$out/gpu$i.log"
done
python -m vllm.entrypoints.openai.api_server --host 127.0.0.1 --port "$port" \
  --model "$MODEL_DIR" --served-model-name lab-qwen --dtype bfloat16 \
  --max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens 2048 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.35 --generation-config vllm \
  --disable-log-requests --enforce-eager > "$out/server.log" 2>&1 &
server=$!
cleanup(){
  kill -TERM "$server" 2>/dev/null || true
  wait "$server" || true
}
trap cleanup EXIT
for i in {1..180}; do
  kill -0 "$server" || exit 1
  if curl -fsS --max-time 2 "$base/health" >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fsS --max-time 2 "$base/health" >/dev/null
gpu_state > "$out/serving.csv"
rc=0
for mode in open closed chat; do
  jobs=jobs
  if [[ $mode == chat ]];then jobs=messages;fi
  moelab-bench llm --config "examples/$mode.json" --jobs "examples/$jobs.json" \
    --base-url "$base/v1" --model lab-qwen --out "$out/$mode" > "$out/$mode.log" || rc=$?
done
gpu_state > "$out/after.csv"
cleanup
trap - EXIT
gpu_state > "$out/stopped.csv"
exit "$rc"
