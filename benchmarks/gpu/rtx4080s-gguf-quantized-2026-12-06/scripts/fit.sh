#!/bin/bash
# `glyd-engine fit` of each model given, on this machine's GPU (no model is loaded), under the machine's GPU lock. usage: fit.sh MODEL[:LEVEL]...   (the Hub cache is the work directory's, as session.sh)
set -uo pipefail
W=${W:?the work directory on the machine}
HUBMOUNT=(); HFENV=(-e HF_HUB_CACHE=/w/hub)
(
flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
docker run --rm --name ggufq-fit --gpus all --memory=8g -v glyd-ci-cache:/cache:ro -v $W:/w "${HUBMOUNT[@]}" -e HOME=/w/home "${HFENV[@]}" -e HF_HUB_OFFLINE=1 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c 'for m in "$@"; do echo "\$ glyd-engine fit $m"; /w/target/release/glyd-engine fit $m 2>&1; echo "exit $?"; done' -- "$@" 2>&1 | sed -n '/^\$ glyd-engine/,$p'
) 9> $HOME/glyd-scratch/gpu.lock
