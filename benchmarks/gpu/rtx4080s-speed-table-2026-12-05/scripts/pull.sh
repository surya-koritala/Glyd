#!/bin/bash
# The downloads of this record, into the work directory's own Hub cache and GGUF directory (deleted when the record was done), no token given:
# a release by Glyd's own downloader (pull.sh release REPO), a GGUF file by the Hub's plain file URL (pull.sh gguf REPO REVISION FILE).
set -uo pipefail
W=${W:?the work directory on the machine}
{
  echo "== $* $(date -u +%FT%TZ); free on the disk: $(df -h --output=avail / | tail -1)"
  case $1 in
    release) docker run --rm --name speedtab-pull --memory=8g --network host -v $W:/w -e HOME=/tmp -e HF_HUB_CACHE=/w/hub \
               nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '/w/target/release/glyd-engine pull "$1" 2>&1 | tr "\r" "\n" | tail -3; echo "exit ${PIPESTATUS[0]}"; du -sb /w/hub/models--$(echo "$1" | sed "s|/|--|"); ls /w/hub/models--$(echo "$1" | sed "s|/|--|")/snapshots; chown -R 1000:1000 /w/hub' -- "$2" 2>&1 | sed -n '/^[^=W ]/p' | grep -v 'NVIDIA\|license\|pulling' ;;
    gguf) curl -sSfL --retry 3 -o "$W/gguf/$4" -w 'http %{http_code}, %{size_download} bytes, %{time_total} s\n' "https://huggingface.co/$2/resolve/$3/$4"
          echo "exit $?"; sha256sum "$W/gguf/$4" | sed "s|$W/gguf/||" ;;
  esac
  echo "== end $(date -u +%FT%TZ); free on the disk: $(df -h --output=avail / | tail -1)"
} >> $W/out/pull.log 2>&1
