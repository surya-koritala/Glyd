#!/bin/bash
# Downloads GGUF files of a Hub repository at a fixed revision into $W/gguf (public files, no token): curl of the Hub's file URL, then the file's
# size and sha256 held against the Hub's own (its tree API's LFS oid). One line a file in $W/out/pull.log.
# usage: pull.sh REPO REVISION FILE...
set -uo pipefail
W=${W:?the work directory on the machine}
REPO=$1; REV=$2; shift 2
mkdir -p $W/gguf $W/out
tree=$(curl -sS "https://huggingface.co/api/models/$REPO/tree/$REV")
for f in "$@"; do
  want=$(jq -r --arg f "$f" '.[] | select(.path == $f) | "\(.size) \(.lfs.oid)"' <<< "$tree")
  t0=$(date +%s)
  curl -sSfL --retry 3 -o $W/gguf/$f "https://huggingface.co/$REPO/resolve/$REV/$f" || { echo "$REPO $f: download failed" >> $W/out/pull.log; continue; }
  t1=$(date +%s)
  got="$(stat -c %s $W/gguf/$f) $(sha256sum $W/gguf/$f | cut -d' ' -f1)"
  [ "$got" = "$want" ] && same=same || same="DIFFERENT (the Hub says $want)"
  echo "$REPO@${REV:0:10} $f bytes $(cut -d' ' -f1 <<< "$got") sha256 $(cut -d' ' -f2 <<< "$got") $((t1 - t0)) s, as the Hub lists it: $same" >> $W/out/pull.log
done
