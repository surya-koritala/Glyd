#!/bin/bash
# `glyd-engine fit` of each model given, on this machine's GPU (no model is loaded). usage: fit.sh MODEL[:LEVEL]...   env HUB as session.sh
set -uo pipefail
W=${W:-$HOME/glyd-scratch/ocr2rec}
HUBMOUNT=(); HFENV=(-e HF_HOME=/cache/hf)
[ -n "${HUB:-}" ] && { HUBMOUNT=(-v "$HUB:/hub"); HFENV=(-e HF_HUB_CACHE=/hub); }
docker run --rm --name ocr2rec-fit --gpus all --memory=8g -v glyd-ci-cache:/cache:ro -v $W:/w "${HUBMOUNT[@]}" -e HOME=/w/home "${HFENV[@]}" -e HF_HUB_OFFLINE=1 \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c 'for m in "$@"; do echo "\$ glyd-engine fit $m"; /w/target/release/glyd-engine fit $m 2>&1; echo "exit $?"; done' -- "$@" 2>&1 | sed -n '/^\$ glyd-engine/,$p'
