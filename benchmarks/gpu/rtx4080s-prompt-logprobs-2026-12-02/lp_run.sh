#!/bin/bash
# promptlpcheck on the GPU, under the GPU lock, in the CI image. usage: lp_run.sh CASE...
set -uo pipefail
W=$HOME/glyd-scratch/measure
mkdir -p $W/out
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $(date -u +%FT%TZ); containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader
    docker run --rm --name measure-lp --gpus all --memory=12g --memory-swap=12g -v $W:/w nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
      for c in "$@"; do echo "\$ glyd-engine promptlpcheck $c"; /w/target/release/glyd-engine promptlpcheck $c 2>&1 | grep -v "^$"; echo "exit ${PIPESTATUS[0]}"; done' -- "$@" 2>&1 | sed -n '/^\$ glyd-engine/,$p'
    echo "== end $(date -u +%FT%TZ)"
  } > $W/out/promptlpcheck.txt 2>&1
) 9> $HOME/glyd-scratch/gpu.lock
cat $W/out/promptlpcheck.txt
