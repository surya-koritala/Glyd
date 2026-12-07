#!/bin/bash
# A release into the work directory's own Hub cache by Glyd's own downloader, no token: pull.sh REPO
set -uo pipefail
W=${W:?the work directory on the machine}
mkdir -p $W/out $W/hf
{
  echo "== $* $(date -u +%FT%TZ); free on the disk: $(df -h --output=avail / | tail -1)"
  docker run --rm --name cimodels-pull --memory=8g -v $W:/w -e HOME=/tmp -e HF_HOME=/w/hf nvidia/cuda:13.0.3-devel-ubuntu24.04 \
    bash -c '/w/target/release/glyd-engine pull "$1" 2>&1 | tr "\r" "\n" | tail -3; echo "exit ${PIPESTATUS[0]}"; d=/w/hf/hub/models--$(echo "$1" | sed "s|/|--|"); du -sb $d; ls $d/snapshots; chown -R 1000:1000 /w/hf' -- "$1"
  echo "== end $(date -u +%FT%TZ); free on the disk: $(df -h --output=avail / | tail -1)"
} >> $W/out/pull.log 2>&1
