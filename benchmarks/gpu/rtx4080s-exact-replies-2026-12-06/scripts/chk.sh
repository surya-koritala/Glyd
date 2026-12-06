#!/bin/bash
# The engine's checks in the GPU job's image under the machine's GPU lock. usage: chk.sh TAG CMDS_FILE   (a line a command; E is the binary, D the release's directory)
set -uo pipefail
cd ${W:?the work directory on the machine}
TAG=$1; CMDS=$2
(
  flock -w 3600 9 || { echo "no lock in 60 minutes"; exit 1; }
  for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
# (CI's GPU job does not take the lock and reads the card only at its start: no run begins while one is in progress on the machine's GPU runner, up to an hour's wait;
  # whether one is running when this run ends is written to out/ci-overlap.log)
  ci_busy() { pgrep -f "actions-runners/surya-koritala-glyd/bin/Runner.Worker" > /dev/null; }
  for _ in $(seq 1 360); do ci_busy || break; sleep 10; done
  for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  docker run --rm --name exact-checks --gpus all --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -e BIN=${BIN:-exact} -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    E=/w/bin/$BIN; D=$(ls -d /w/hub/models--ibm-granite--granite-4.2-3b/snapshots/* 2>/dev/null | head -1); S=$(ls -d /w/hub/models--ibm-granite--granite-swash-3b/snapshots/* 2>/dev/null | head -1)
    while IFS= read -r line; do
      [ -z "$line" ] && continue
      echo "\$ $line"
      eval "$line" > /tmp/o.txt 2>&1; rc=$?
      grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | cut -c1-600 | tail -${N:-80}
      echo "exit $rc"
    done < /w/'$CMDS'
  ' > $W/out/chk-$TAG.txt 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
pgrep -f "actions-runners/surya-koritala-glyd/bin/Runner.Worker" > /dev/null && echo "chk $TAG: a CI GPU job was in progress when this run ended $(date -u +%FT%TZ)" >> $W/out/ci-overlap.log
echo "chk $TAG done $(date -u +%T)" >> $W/out/steps.log
