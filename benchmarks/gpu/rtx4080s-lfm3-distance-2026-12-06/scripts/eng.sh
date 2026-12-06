#!/bin/bash
# The engine at penguin held to a reference's recorded rows (refvar.sh's FILE), its own rows written out: `usercheck --ref-from`, under the GPU lock and only
# while no other process is on the card. Run only when the repository shows no GPU workflow in progress. usage: eng.sh NAME REC ARGS [ENV...]
set -uo pipefail
W=${W:?the work directory on the machine}; NAME=$1; REC=$2; ARGS=$3; shift 3
E=""; for v in "$@"; do E="$E -e $v"; done
mkdir -p $W/out/$NAME
(
  flock -w 3600 9 || { echo "no lock in 60 minutes"; exit 1; }
  for _ in $(seq 1 300); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  echo "$NAME start $(date -u +%T) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) others $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) load $(cut -d' ' -f1 /proc/loadavg) containers $(docker ps --format '{{.Names}}' | tr '\n' ' ')" >> $W/out/steps.log
  docker run --rm --name lfm3dist-eng --gpus all --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -e GLYD_REF_DUMP=/w/out/$NAME $E \
    -e ARGS="$ARGS" -e REC=$REC -e SHOWN="$*" -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    D=$(ls -d /w/hub/models--LiquidAI--LFM3-1.7B/snapshots/*)
    echo "\$ $SHOWN glyd-engine usercheck --dir DIR --ref-from $REC --level penguin $ARGS" | sed "s|/w/out/||g"
    timeout 900 /w/bin/main usercheck --dir $D --ref-from /w/out/$REC --level penguin $ARGS > /tmp/o.txt 2>&1; rc=$?
    grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | sed "s|$D|DIR|g; s|/w/out/||g" | cut -c1-1500 | tail -40; echo "exit $rc"; chown -R 1000:1000 /w/out
  ' > $W/out/$NAME.txt 2>&1
  echo "$NAME done $(date -u +%T) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" >> $W/out/steps.log
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
