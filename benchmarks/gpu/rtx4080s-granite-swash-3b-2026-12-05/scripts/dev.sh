#!/bin/bash
# One development command of the engine on the GPU, under the machine's GPU lock, in the GPU job's image; its output and its seconds to out/TAG.txt.
# usage: dev.sh TAG COMMAND [args...]
set -uo pipefail
W=${W:?the work directory on the machine}
TAG=$1; shift
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "\$ glyd-engine $*"
    echo "start $(date -u +%FT%TZ); containers: $(docker ps --format '{{.Names}}' | tr '\n' ' '); gpu: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    t0=$EPOCHREALTIME
    timeout 2400 docker run --rm --name swashrec-dev --gpus all --memory=28g --memory-swap=28g -v glyd-ci-cache:/cache:ro -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 ${DEVENV:-} \
      nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/target/release/glyd-engine "$@" 2>&1 | sed -n '/^==========$/,/^$/!p' | grep -v 'NVIDIA Deep Learning Container License\|By pulling and using\|developer.nvidia.com/ngc\|A copy of this license\|Container image Copyright\|^CUDA Version\|^$'
    echo "exit ${PIPESTATUS[0]}; seconds $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.1f", b - a }')"
  } > $W/out/$TAG.txt 2>&1
) 9> $HOME/glyd-scratch/gpu.lock
