#!/bin/bash
# One Glyd server (the engine built here, in the GPU job's image), the prompt files asked of it, the server stopped. Under gpu-run.
# usage: gsession.sh LABEL BIN MODEL "TAG=PROMPTS ..." [serve args...]    env: ENVS ("-e K=V ..."), TOPK, NEW
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd)
LABEL=$1; BIN=$2; MODEL=$3; JOBS=$4; shift 4
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04; PORT=18791; C=nb991-serve
read -ra EXTRA <<< "${ENVS:-}"
mkdir -p $W/out $W/home
{
  echo "== $LABEL $BIN $MODEL $* ${ENVS:-} $(date -u +%FT%TZ)"
  docker run -d --name $C --gpus all --memory=28g --memory-swap=28g --network host -v $W:/w -v /data/hf/hub:/hub:ro \
    -e HF_HUB_OFFLINE=1 -e HOME=/w/home -e HF_HUB_CACHE=/hub "${EXTRA[@]}" $IMG $BIN serve "$MODEL" --port $PORT "$@" > /dev/null
  ready=0
  for _ in $(seq 1 1200); do
    curl -sf --max-time 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && { ready=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' $C 2> /dev/null)" = true ] || break
    sleep 0.5
  done
  if [ $ready = 1 ]; then
    name=$(curl -s http://127.0.0.1:$PORT/v1/models | jq -r '.data[0].id')
    for job in $JOBS; do
      tag=${job%%=*}; prompts=${job#*=}
      timeout 3000 bash $W/ask.sh http://127.0.0.1:$PORT "$name" $prompts $W/out/$tag ${TOPK:-5} ${NEW:-1} '{}' '{}'
      echo "$tag: client rc=$?"
    done
  else
    echo "the server did not come up"
  fi
  docker logs $C > $W/out/serve-$LABEL.log 2>&1
  docker stop -t 20 $C > /dev/null; docker rm $C > /dev/null
  echo "== end $(date -u +%FT%TZ)"
} > $W/out/run-$LABEL.log 2>&1
