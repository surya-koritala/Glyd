#!/bin/bash
# `glyd-engine fit` of each model given, on this machine's GPU (no model is loaded), in a container with no memory limit of its own, so that the
# planner reads the machine's memory (MEM=56g: with that limit, as a serving container of this record has). usage: fit.sh MODEL[:LEVEL]...
set -uo pipefail
W=${W:?the work directory of this record on the machine}
echo "host: $(grep -E 'MemTotal|MemAvailable' /proc/meminfo | tr -s ' ' | tr '\n' ' '); containers: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
docker run --rm --name bolt-fit --gpus all ${MEM:+--memory=$MEM --memory-swap=$MEM} -v $W:/w -v $W/hub:/hub:ro -v $W/hub2:/hub2:ro -e HOME=/w/home -e HF_HUB_CACHE=${CACHE:-/hub} -e HF_HUB_OFFLINE=1 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c 'for m in "$@"; do echo "\$ glyd-engine fit $m"; /w/target/release/glyd-engine fit $m 2>&1; echo "exit $?"; done' -- "$@" 2>&1 | sed -n '/^\$ glyd-engine/,$p'
