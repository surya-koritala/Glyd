#!/bin/bash
# The two downloads of this record, into the work directory's own Hub cache and GGUF directory (deleted when the record was done), no token given:
# the release by Glyd's own downloader, the one GGUF file by the Hub's plain file URL.
# usage: pull.sh REPO GGUF_REPO GGUF_FILE
set -uo pipefail
W=${W:?the work directory on the machine}
{
  echo "== pull $1 $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
  docker run --rm --name granite42-pull --memory=8g --network host -v $W:/w -e HOME=/tmp -e HF_HUB_CACHE=/w/hub \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '/w/target/release/glyd-engine pull "$1" 2>&1 | tr "\r" "\n" | tail -25; echo "exit ${PIPESTATUS[0]}"; du -sb /w/hub/models--$(echo "$1" | sed "s|/|--|"); chown -R 1000:1000 /w/hub' -- "$1" 2>&1 | sed -n '/^[^=W ]/p'
  echo "== end $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
  echo "== curl $2 $3 $(date -u +%FT%TZ)"
  curl -sSfL --retry 3 -o "$W/gguf/$3" -w 'http %{http_code}, %{size_download} bytes, %{time_total} s\n' "https://huggingface.co/$2/resolve/main/$3"
  echo "exit $?"
  sha256sum "$W/gguf/$3" | sed "s|$W/gguf/||"
  echo "== end $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
} > $W/out/pull.log 2>&1
echo done >> $W/out/pull.log
