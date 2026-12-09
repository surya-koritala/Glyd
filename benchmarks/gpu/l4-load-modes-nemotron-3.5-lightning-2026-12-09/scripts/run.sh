#!/bin/bash
# #577 on the GPU machine: a release whose plan keeps weights in the computer's memory on this card (Nemotron 3.5 Lightning 30B-A3B at kestrel, 25.8 GB, on a
# 23 GB L4): what fit plans, then lock_inner.sh in containers of CI's image: lock and mmap; lock under a limit of 64 KiB; lock and mmap under memory pressure.
# usage: run.sh STAGE [MEM]   (STAGE: pull | plain | pressure; MEM the container's GiB; W a directory with lock_inner.sh, out/ and hf/)
set -uo pipefail
W=${W:-$PWD}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
M=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:kestrel
STAGE=$1; MEM=${2:-56}
mkdir -p $W/hf $W/out $W/home
run() { what=$1; mode=$2; press=$3; shift 3; echo; echo "--- $what"; docker run --rm --gpus all --network host -v glyd-ci-cache:/cache:ro -v $W:/w -e HF_HOME=/w/hf -e HOME=/w/home "$@" $IMG bash -c "apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 curl bc procps > /dev/null; bash /w/lock_inner.sh $M $mode $press"; }
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  echo "== $(date -u +%FT%TZ) $STAGE $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader); containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  case $STAGE in
    pull) docker run --rm --gpus all -v glyd-ci-cache:/cache:ro -v $W:/w -e HF_HOME=/w/hf -e HOME=/w/home $IMG bash -c "/cache/target-sm89/release/glyd-engine pull $M 2>&1 | tail -n 4; /cache/target-sm89/release/glyd-engine fit $M 2>&1 | tail -n 12; /cache/target-sm89/release/glyd-engine fit $M --json > /w/out/fit-577.json 2>&1; true" ;;
    plain)
      run "lock, the container's default limit" lock 0 --memory=${MEM}g --memory-swap=${MEM}g
      run "mmap" mmap 0 --memory=${MEM}g --memory-swap=${MEM}g
      run "lock, a limit of 64 KiB" lock 0 --memory=${MEM}g --memory-swap=${MEM}g --ulimit memlock=65536:65536 ;;
    pressure)
      run "lock, memory pressure in a container of $MEM GiB" lock 1 --memory=${MEM}g --memory-swap=${MEM}g --shm-size=${MEM}g
      run "mmap, memory pressure in a container of $MEM GiB" mmap 1 --memory=${MEM}g --memory-swap=${MEM}g --shm-size=${MEM}g ;;
  esac
  echo; echo "== end $(date -u +%FT%TZ)"
) 9> "$HOME/glyd-scratch/gpu.lock"
