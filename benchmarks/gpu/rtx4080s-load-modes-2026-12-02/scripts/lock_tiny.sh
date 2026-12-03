#!/bin/bash
# `--load-mode lock` on a model that has weights mapped on the host (a random model of Qwen3.8-Flash-Next's layout, `logitsmodel qwen4x DIR --servable`: its tables read by rows,
# 1,589,248 bytes): under the container's default limit of locked memory, under a limit of 64 KiB, and under memory pressure inside a container of 1 GiB with no swap, beside mmap.
set -uo pipefail
W=$HOME/glyd-scratch/measure
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $(date -u +%FT%TZ); containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    run() { what=$1; shift; echo; echo "--- $what"; docker run --rm --name measure-lock --gpus all "$@" 2>&1 | sed -n '/^locked memory limit/,$p'; }
    run "lock, the default limit" --memory=4g --memory-swap=4g -v $W:/w $IMG bash /w/lock_inner.sh lock 0
    run "lock, a limit of 64 KiB (--ulimit memlock=65536:65536)" --memory=4g --memory-swap=4g --ulimit memlock=65536:65536 -v $W:/w $IMG bash /w/lock_inner.sh lock 0
    run "lock, memory pressure in a container of 1 GiB" --memory=1g --memory-swap=1g --shm-size=2g -v $W:/w $IMG bash /w/lock_inner.sh lock 1
    run "mmap, memory pressure in a container of 1 GiB" --memory=1g --memory-swap=1g --shm-size=2g -v $W:/w $IMG bash /w/lock_inner.sh mmap 1
    echo; echo "== end $(date -u +%FT%TZ)"
  } > $W/out/lock-random-model.txt 2>&1
) 9> $HOME/glyd-scratch/gpu.lock
cat $W/out/lock-random-model.txt
