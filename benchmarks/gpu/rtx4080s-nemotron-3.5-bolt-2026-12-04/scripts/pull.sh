#!/bin/bash
# The one download of this record: the release fetched by Glyd's own downloader into a Hub cache of this record's own ($W/hub), no token given.
# usage: pull.sh REPO
set -uo pipefail
W=${W:?the work directory of this record on the machine}
{
  echo "== pull $1 $(date -u +%FT%TZ); disk: $(df -BG --output=avail,pcent / | tail -1)"
  t0=$EPOCHREALTIME
  timeout 28800 docker run --rm --name bolt-pull --memory=8g --network host -v $W:/w:ro -v $W/hub:/hub -e HOME=/tmp -e HF_HUB_CACHE=/hub \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '/w/target/release/glyd-engine pull "$1" 2>&1 | tr "\r" "\n" | tail -25; echo "exit ${PIPESTATUS[0]}"; du -sb /hub/models--$(echo "$1" | sed "s|/|--|")' -- "$1" 2>&1 | sed -n '/^[^=W ]/p'
  echo "seconds $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.0f", b - a }')"
  echo "== end $(date -u +%FT%TZ); disk: $(df -BG --output=avail,pcent / | tail -1)"
} >> $W/out/pull.log 2>&1
