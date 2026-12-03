#!/bin/bash
# One server of the real model under the GPU lock, the client run against it, the server stopped. usage: kv_run.sh TAG KV_HOST_GIB [client args...]
set -uo pipefail
W=$HOME/glyd-scratch/kvcost
TAG=$1; GIB=$2; shift 2
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
MODEL=${MODEL:-google/gemma-4-12B-it:kestrel}
PORT=8377
mkdir -p $W/out $W/home
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $TAG $(date -u +%FT%TZ)"
    echo "containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; uptime
    docker run -d --name kvcost-serve --gpus all --memory=24g --memory-swap=24g --network host -v glyd-ci-cache:/cache:ro -v $W:/w \
      -e HOME=/w/home -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 ${EXTRA_ENV:-} $IMG \
      /w/${BIN:-glyd-engine-main} serve $MODEL --port $PORT --users ${USERS:-2} --ctx ${CTX:-8192} --no-draft --kv-host-memory $GIB
    ready=0
    for _ in $(seq 1 150); do
      python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:$PORT/v1/models', timeout=2)" 2> /dev/null && { ready=1; break; }
      [ "$(docker inspect -f '{{.State.Running}}' kvcost-serve 2> /dev/null)" = true ] || break
      sleep 2
    done
    if [ $ready = 1 ]; then
      nvidia-smi --query-gpu=memory.used --format=csv,noheader
      timeout 1500 python3 $W/ttft.py http://127.0.0.1:$PORT $W/out/${OUTFILE:-kv-ttft.jsonl} --tag $TAG "$@"
      echo "client rc=$?"
    else
      echo "the server did not come up"
    fi
    echo "containers at the end: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    docker logs kvcost-serve > $W/out/serve-$TAG.log 2>&1
    docker stop -t 20 kvcost-serve > /dev/null; docker rm kvcost-serve > /dev/null
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
    echo "== end $(date -u +%FT%TZ)"
  } > $W/out/run-$TAG.log 2>&1
) 9> $HOME/glyd-scratch/gpu.lock
echo done >> $W/out/run-$TAG.log
