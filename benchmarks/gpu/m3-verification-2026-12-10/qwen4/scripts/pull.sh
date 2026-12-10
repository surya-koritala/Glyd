#!/bin/bash
# Downloads the release into this directory's own Hub cache (public, no token), with the engine of CI's cache (read only) as the downloader, in CI's image.
# usage: pull.sh [MODEL]   (deleted when the work is done)
set -uo pipefail
W=${W:?the work directory on the machine}
M=${1:-Qwen/Qwen4-35B-A3B}
mkdir -p $W/hf $W/home
echo "start $(date -u +%FT%TZ); $(df -h / | tail -1)" > $W/pull.log
docker run --rm --name rec-pull --user $(id -u):$(id -g) -v glyd-ci-cache:/cache:ro -v $W:/w -e HF_HUB_CACHE=/w/hf -e HOME=/w/home \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c "/cache/target-sm89/release/glyd-engine pull $M 2>&1 | grep -v '%' | tail -n 20" >> $W/pull.log 2>&1
echo "PULL-RC=$? end $(date -u +%FT%TZ); $(df -h / | tail -1)" >> $W/pull.log
du -sh $W/hf >> $W/pull.log
