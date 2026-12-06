#!/bin/bash
# The layer check on the release's own tensors along one sequence of tokens, each row's residual after each layer printed (GLYD_KINDCHECK_ROWS), under the GPU
# lock and only while no other process is on the card. usage: kind.sh NAME TOKENSFILE STEPS [ENV...]
set -uo pipefail
W=${W:?the work directory on the machine}; NAME=$1; T=$(cat $2); STEPS=$3; shift 3
E=""; for v in "$@"; do E="$E -e $v"; done
(
  flock -w 3600 9 || { echo "no lock in 60 minutes"; exit 1; }
  for _ in $(seq 1 300); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  echo "$NAME start $(date -u +%T) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) others $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) load $(cut -d' ' -f1 /proc/loadavg) containers $(docker ps --format '{{.Names}}' | tr '\n' ' ')" >> $W/out/steps.log
  docker run --rm --name lfm3dist-kind --gpus all --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -e GLYD_KINDCHECK_ROWS=1 $E \
    -e T=$T -e STEPS=$STEPS -e SHOWN="$*" -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    D=$(ls -d /w/hub/models--LiquidAI--LFM3-1.7B/snapshots/*)
    echo "\$ GLYD_KINDCHECK_ROWS=1 $SHOWN glyd-engine kindcheck lfm3 --dir DIR --ctx 1024 --chunk 800 --steps $STEPS --sequence --tokens (the file)"
    timeout 1200 /w/bin/main kindcheck lfm3 --dir $D --scratch /w/kc --ctx 1024 --chunk 800 --steps $STEPS --sequence --tokens $T > /tmp/o.txt 2>&1; rc=$?
    grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | sed "s|$D|DIR|g" | cut -c1-400; echo "exit $rc"; chown -R 1000:1000 /w/out /w/kc
  ' > $W/out/$NAME.txt 2>&1
  echo "$NAME done $(date -u +%T) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" >> $W/out/steps.log
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
