#!/bin/bash
# The six keepcheck --kv-host runs of the GPU job, under the GPU lock. usage: keep.sh BIN TAG
set -uo pipefail
W=$HOME/glyd-scratch/kvcost
BIN=$1; TAG=$2
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
mkdir -p $W/out $W/home
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  docker run --rm --name kvcost-keep --gpus all --memory=24g --memory-swap=24g -v glyd-ci-cache:/cache:ro -v $W:/w \
    -e HOME=/w/home -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e GLYD_ENGINE_PAGES=24 $IMG bash -c '
      E=/w/'$BIN'
      for c in gemma4 qwen35 dense kimi; do $E keepcheck $c --kv-host; echo "rc=$? $c"; done
      for c in gemma4 qwen35; do $E keepcheck $c --kv-host --kv12; echo "rc=$? $c --kv12"; done
    ' > $W/out/keep-$TAG.log 2>&1
) 9> $HOME/glyd-scratch/gpu.lock
grep -E "PASS|FAIL|rc=|rror" $W/out/keep-$TAG.log
