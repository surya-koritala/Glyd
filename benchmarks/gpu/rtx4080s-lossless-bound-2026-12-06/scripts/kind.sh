#!/bin/bash
# The layer check on a release's own tensors along one sequence of tokens (the GPU's kinds against the CPU reference, layer by layer, and the residual
# against the reference's own run after each layer), under the GPU lock. usage: kind.sh REPO CASE NAME TOKENSFILE STEPS
set -uo pipefail
W=${W:?the work directory on the machine}; REPO=$1; CASE=$2; NAME=$3; T=$(cat $4); STEPS=$5
mkdir -p $W/kc
(
  flock -w 3600 9 || { echo "no lock in 60 minutes"; exit 1; }
  for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  echo "$NAME start $(date -u +%T) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) load $(cut -d' ' -f1 /proc/loadavg) containers $(docker ps --format '{{.Names}}' | tr '\n' ' ')" >> $W/out/steps.log
  docker run --rm --name lossless-kind --gpus all --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 \
    -e REPO=$REPO -e CASE=$CASE -e T=$T -e STEPS=$STEPS -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    D=$(ls -d /w/hub/models--$(echo $REPO | sed "s|/|--|")/snapshots/*)
    echo "\$ glyd-engine kindcheck $CASE --dir DIR --ctx 1024 --chunk 800 --steps $STEPS --sequence --tokens (the file)"
    timeout 3000 /w/bin/main kindcheck $CASE --dir $D --scratch /w/kc --ctx 1024 --chunk 800 --steps $STEPS --sequence --tokens $T > /tmp/o.txt 2>&1; rc=$?
    grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | sed "s|$D|DIR|g" | cut -c1-600; echo "exit $rc"; chown -R 1000:1000 /w/out /w/kc
  ' > $W/out/$NAME.txt 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
echo "$NAME done $(date -u +%T)" >> $W/out/steps.log
