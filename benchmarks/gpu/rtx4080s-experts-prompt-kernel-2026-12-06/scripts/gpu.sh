#!/bin/bash
# One command of a binary of $W/bin in the GPU job's image, under the machine's GPU lock, on the tree in $W/$SRC (default src); the releases in
# $W/hub (the Hub's cache layout). The log: $W/out/NAME.log, with the card's processes before it.
# usage: W=/the/work/directory GPU_LOCK=/the/lock/file gpu.sh NAME BINARY [NAME=VALUE ...] -- ARGUMENTS...
#   gpu.sh bits glyd-engine.new GLYD_GPU_MOE_SLOTS=1 -- moecheck --kernels                         the small random models, K in one block
#   gpu.sh bits glyd-engine.new -- moecheck --kernels swash --dir /w/hub/.../snapshots/REV --level kestrel   a release
#   gpu.sh time glyd-engine.new -- moecheck --kernels swash --dir ... --level penguin --time --rows 64,128,...   crossover.txt
set -uo pipefail
W=${W:?the work directory on the machine}; NAME=$1; B=$2; shift 2
ENVS=()
while [ "$1" != "--" ]; do ENVS+=(-e "$1"); shift; done; shift
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  echo "before: gpu $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) $(date -u +%FT%TZ) gpu processes [$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | sed 's|.*/||' | tr '\n' ';')]"
  docker run --rm --gpus all --memory=40g --memory-swap=40g -v glyd-ci-cache:/cache:ro -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 "${ENVS[@]}" \
    -w /w/${SRC:-src} nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/bin/$B "$@" 2>&1 | grep -v "^$\|NVIDIA\|license\|^==\|CUDA Version\|Container image\|By pulling\|copy of this"
  echo "exit ${PIPESTATUS[0]}"
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share} > $W/out/$NAME.log 2>&1
tail -n 25 $W/out/$NAME.log
