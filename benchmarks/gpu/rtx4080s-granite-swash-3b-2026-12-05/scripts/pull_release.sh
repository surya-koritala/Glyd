#!/bin/bash
# One release fetched by Glyd's own downloader into the work directory's own Hub cache (deleted when the record was done), no token given.
# usage: pull_release.sh REPO TAG
set -uo pipefail
W=${W:?the work directory on the machine}
{
  echo "== pull $1 $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
  docker run --rm --name swashrec-pull --memory=8g --network host -v $W:/w -e HOME=/tmp -e HF_HUB_CACHE=/w/hub \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '/w/target/release/glyd-engine pull "$1" 2>&1 | tr "\r" "\n" | tail -4; echo "exit ${PIPESTATUS[0]}"; du -sb /w/hub/models--$(echo "$1" | sed "s|/|--|"); chown -R 1000:1000 /w/hub' -- "$1" 2>&1 | sed -n '/^[^=W ]/p' | grep -v 'NVIDIA\|license\|pulling'
  echo "== end $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
} > $W/out/pull-$2.log 2>&1
