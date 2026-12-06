#!/bin/bash
# One run of `usercheck --ref` on a release at penguin under the GPU lock, every row of the engine and of the CPU reference written out (the measuring
# build's GLYD_REF_DUMP). usage: ref.sh REPO CASE NAME ARGS [ENV...]   (ARGS in one word: "--users 16 --tokens 8 --prompt-tokens 100"; ENV: GLYD_REF_F32=all,
# GLYD_REF_SEQS=/w/out/FILE, GLYD_ENGINE_BATCH_PREFILL=0 ...)
set -uo pipefail
W=${W:?the work directory on the machine}; REPO=$1; CASE=$2; NAME=$3; ARGS=$4; shift 4
E=""; for v in "$@"; do E="$E -e $v"; done
mkdir -p $W/out/$NAME
(
  flock -w 3600 9 || { echo "no lock in 60 minutes"; exit 1; }
  for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  echo "$NAME start $(date -u +%T) gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) load $(cut -d' ' -f1 /proc/loadavg) containers $(docker ps --format '{{.Names}}' | tr '\n' ' ')" >> $W/out/steps.log
  docker run --rm --name lossless-ref --gpus all --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -e GLYD_REF_DUMP=/w/out/$NAME $E \
    -e REPO=$REPO -e CASE=$CASE -e ARGS="$ARGS" -e SHOWN="$*" -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    D=$(ls -d /w/hub/models--$(echo $REPO | sed "s|/|--|")/snapshots/*)
    echo "\$ $SHOWN glyd-engine usercheck $CASE --dir DIR --ref --level penguin $ARGS"
    timeout 3000 /w/bin/main usercheck $CASE --dir $D --ref --level penguin $ARGS > /tmp/o.txt 2>&1; rc=$?
    grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | sed "s|$D|DIR|g" | cut -c1-1200 | tail -80; echo "exit $rc"; chown -R 1000:1000 /w/out
  ' > $W/out/$NAME.txt 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
echo "$NAME done $(date -u +%T)" >> $W/out/steps.log
