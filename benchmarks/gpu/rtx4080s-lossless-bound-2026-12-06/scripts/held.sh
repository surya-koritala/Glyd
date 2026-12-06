#!/bin/bash
# The changed check on a release at penguin, the card held only for the engine's part: the reference's rows recorded first with no GPU
# (usercheck --ref --record), then, under the GPU lock and only while no other process is on the card, the engine held to the file (--ref-from).
# Run only when the repository shows no GPU workflow in progress. usage: held.sh REPO NAME ARGS
set -uo pipefail
W=${W:?the work directory on the machine}; REPO=$1; NAME=$2; ARGS=$3
run() { docker run --rm --name lossless-held $1 --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -e REPO=$REPO -e ARGS="$ARGS" -e NAME=$NAME -e HOW="$2" \
    -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    D=$(ls -d /w/hub/models--$(echo $REPO | sed "s|/|--|")/snapshots/*)
    echo "\$ glyd-engine usercheck --dir DIR $HOW --level penguin $ARGS" | sed "s|/w/out/||"
    timeout 1500 /w/bin/main usercheck --dir $D $HOW --level penguin $ARGS > /tmp/o.txt 2>&1; rc=$?
    grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | sed "s|$D|DIR|g; s|/w/out/||g" | cut -c1-1200 | tail -40; echo "exit $rc"; chown -R 1000:1000 /w/out'; }
run "" "--ref --record /w/out/$NAME.rec" > $W/out/$NAME.txt 2>&1
(
  flock -w 3600 9 || { echo "no lock in 60 minutes"; exit 1; }
  for _ in $(seq 1 180); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  echo "$NAME start $(date -u +%T) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) load $(cut -d' ' -f1 /proc/loadavg) containers $(docker ps --format '{{.Names}}' | tr '\n' ' ')" >> $W/out/steps.log
  run "--gpus all" "--ref-from /w/out/$NAME.rec" >> $W/out/$NAME.txt 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
echo "$NAME done $(date -u +%T)" >> $W/out/steps.log
