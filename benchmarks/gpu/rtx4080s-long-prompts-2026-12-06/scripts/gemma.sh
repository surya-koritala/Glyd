#!/bin/bash
# One bench session of a binary on CI's cached Gemma 4 12B at wren (the cache read only), as the bench job runs it, under the machine's GPU lock.
# usage: gemma.sh TAG BIN     (W: the work directory; GPU_LOCK: the lock file; the result: $W/out/TAG.json, the log $W/out/TAG.log)
set -uo pipefail
W=${W:?the work directory on the machine}; TAG=$1; B=$2
(
  flock -w 3600 9 || { echo "no lock in an hour"; exit 1; }
  echo "before: gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ) gpu processes [$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | sed 's|.*/||' | tr '\n' ';')]"
  docker run --rm --name long-prompts-bench --gpus all --memory=28g --memory-swap=28g -v glyd-ci-cache:/cache:ro -v $W:/w \
    -e HOME=/w/home -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e GLYD_CACHE=/cache/glyd -w /w/out nvidia/cuda:13.0.3-devel-ubuntu24.04 \
    /w/bin/$B bench google/gemma-4-12B-it:wren --suite gate --runs 5 --no-draft --weights-gib 6.3 --label "$TAG" --out /w/out/$TAG.json 2>&1 \
    | grep -v "^$\|NVIDIA\|license\|^==\|CUDA Version\|Container image\|By pulling\|copy of this"
  echo "rc=${PIPESTATUS[0]}"
  echo "after: load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ)"
) 9> ${GPU_LOCK:?the lock file} > $W/out/$TAG.log 2>&1
tail -n 3 $W/out/$TAG.log
