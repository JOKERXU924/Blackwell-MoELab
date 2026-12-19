#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
arm=${1:-local}
action=${2:-replay}
case "$arm" in graph|mixed|fusion|expert|local) ;; *) exit 2;; esac
case "$action" in replay|bench|smoke) ;; *) exit 2;; esac
: "${OLMOE:?Set OLMOE to the pinned OLMoE checkpoint directory}"
export OLMOE="$(realpath "$OLMOE")"
test -f "$OLMOE/config.json"
export CUDA_VISIBLE_DEVICES=0,1 CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_V1=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_HOST_IP=127.0.0.1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_KV_CACHE_LAYOUT=HND NO_PROXY=localhost,127.0.0.1
export VLLM_PLUGINS=moelab_ep,lora_filesystem_resolver P12_MODE=merged P26_SERVICE=stable P30_MODE=bmm P30_VERIFY=0 TEACH_MODE=fullqkv
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
unset NCCL_SHM_LOCALITY
python - <<'PY'
import sys,importlib.metadata as md
if not __debug__:sys.exit('Assertions must be enabled')
for line in open('versions.txt'):
    name,version=line.split()
    assert md.version(name).split('+')[0]==version, name
for name in ('moelab_ep','queue17'):
    matches=md.entry_points(group='vllm.general_plugins',name=name)
    assert len(matches)==1,(name,'install the project in a clean environment')
PY
mkdir -p runs
d=$(mktemp -d "$root/runs/ep-$arm-XXXXXXXX")
echo "$d"
cp plan.json reference.json design.json base.json direct.json "$d/"
cd "$d"
mkdir raw
for ARM in bmm "$arm";do
 export ARM P31=$ARM
 if [[ $ARM == local ]];then export P31=expert NCCL_SHM_LOCALITY=1;fi
 VLLM_ENABLE_V1_MULTIPROCESSING=0 timeout 1200 python "$root/replay.py" >"$ARM.log" 2>&1 || { tail -40 "$ARM.log";exit 1; }
 python "$root/check.py" "$ARM"
done
if [[ $action == replay ]];then exit 0;fi
python -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',18751)); s.close()"
export CASE=ep ROLE=P VLLM_PLUGINS=queue17,moelab_ep,lora_filesystem_resolver RUN_ID="EP-$arm-$(date +%Y%m%dT%H%M%S)"
python -m vllm.entrypoints.cli.main serve "$OLMOE" --served-model-name olmoe --host 127.0.0.1 --port 18751 \
 --dtype bfloat16 --max-model-len 1024 --max-num-batched-tokens 1024 --num-gpu-blocks-override 256 \
 --no-enable-prefix-caching --enable-chunked-prefill --no-async-scheduling --max-num-seqs 8 \
 --compilation-config '{"level":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8]}' \
 --generation-config vllm --seed 5090 --tensor-parallel-size 2 --pipeline-parallel-size 1 --block-size 16 \
 --disable-custom-all-reduce --gpu-memory-utilization 0.70 --enable-log-requests --enable-expert-parallel \
 --hf-overrides '{"architectures":["EP12OlmoeForCausalLM"]}' >raw/service.log 2>&1 &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
export EP_ACTION="$action"
timeout 1800 python "$root/client.py" ep
