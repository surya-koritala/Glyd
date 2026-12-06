#!/bin/bash
# A release into the work directory's own Hub cache by Glyd's own downloader, no token given. usage: pull.sh REPO
set -uo pipefail
W=${W:?the work directory on the machine}
{
  echo "== $* $(date -u +%FT%TZ); free on the disk: $(df -h --output=avail / | tail -1)"
  docker run --rm --name lfm3dist-pull --memory=8g --network host -v $W:/w -e HOME=/tmp -e HF_HUB_CACHE=/w/hub \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '/w/bin/main pull "$1" 2>&1 | tr "\r" "\n" | tail -3; echo "exit ${PIPESTATUS[0]}"; du -sb /w/hub/models--$(echo "$1" | sed "s|/|--|"); ls /w/hub/models--$(echo "$1" | sed "s|/|--|")/snapshots; chown -R 1000:1000 /w/hub' -- "$1" 2>&1 | sed -n '/^[^=W ]/p' | grep -v 'NVIDIA\|license\|pulling'
  echo "== end $(date -u +%FT%TZ); free on the disk: $(df -h --output=avail / | tail -1)"
} >> $W/out/pull.log 2>&1
