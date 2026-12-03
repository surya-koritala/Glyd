#!/bin/bash
# The one download of this record: the release fetched by Glyd's own downloader into the Hub cache the machine's GPU job uses, no token given.
# usage: pull.sh REPO
set -uo pipefail
W=${W:-$HOME/glyd-scratch/realcmp}
{
  echo "== pull $1 $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
  docker run --rm --name realcmp-pull --memory=8g --network host -v glyd-ci-cache:/cache -v $W:/w:ro -e HOME=/tmp -e HF_HOME=/cache/hf \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '/w/target/release/glyd-engine pull "$1" 2>&1 | tr "\r" "\n" | tail -25; echo "exit ${PIPESTATUS[0]}"; du -sb /cache/hf/hub/models--$(echo "$1" | sed "s|/|--|")' -- "$1" 2>&1 | sed -n '/^[^=W ]/p'
  echo "== end $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
} > $W/out/pull.log 2>&1
