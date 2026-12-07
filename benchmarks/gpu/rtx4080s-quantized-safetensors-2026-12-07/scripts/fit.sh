#!/bin/bash
# `glyd-engine fit` of each model given, on this machine's GPU (no model is loaded). usage: fit.sh MODEL[:LEVEL]...   (the Hub cache is the work directory's, as session.sh)
set -uo pipefail
W=${W:?the work directory on the machine}
HUBMOUNT=(); HFENV=(-e HF_HUB_CACHE=/w/hub)
docker run --rm --name q178-fit --gpus all --memory=8g -v glyd-ci-cache:/cache:ro -v $W:/w "${HUBMOUNT[@]}" -e HOME=/w/home "${HFENV[@]}" $( [ "${ONLINE:-}" = 1 ] || printf -- "-e HF_HUB_OFFLINE=1") \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c 'for m in "$@"; do echo "\$ glyd-engine fit $m"; /w/target/release/glyd-engine fit $m 2>&1; echo "exit $?"; done' -- "$@" 2>&1 | sed -n '/^\$ glyd-engine/,$p'
