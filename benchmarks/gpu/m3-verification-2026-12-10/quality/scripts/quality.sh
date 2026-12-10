#!/bin/bash
# The quality bar on a release served on the GPU machine, as a user runs it: `glyd-engine pull`, `glyd-engine prepare MODEL:LEVEL` (the pack of a lossy
# level, made once), `glyd-engine quality MODEL:LEVEL --out FILE` (which starts `glyd-engine serve` of that level and measures it), and `glyd-engine
# quality --card PENGUIN.json LEVEL.json` (publish or refuse). Each GPU step is one locked run through gpu-run, in a container of the GPU job's image.
# usage: quality.sh pull | prepare LEVEL | measure LEVEL [AGAIN] | cards   (AGAIN: a name for a second measurement of the level, kept apart)
#   QW: the work directory (hf/, home/, tmp/, out/ in it); E: the engine; MODEL: the release (ibm-granite/granite-4.2-3b)
set -uo pipefail
QW=${QW:-$PWD}
E=${E:?the engine, built from main as the GPU job builds it}
MODEL=${MODEL:-ibm-granite/granite-4.2-3b}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
tag=$(basename "$MODEL")
mkdir -p "$QW/hf" "$QW/home" "$QW/tmp" "$QW/out"
ctr() { docker run --rm "$@"; }
args=(--network host --user "$(id -u):$(id -g)" -v "$QW:$QW" -v "$(dirname "$E"):$(dirname "$E"):ro" -e HF_HOME="$QW/hf" -e HOME="$QW/home" -e TMPDIR="$QW/tmp")
locked() { ~/bin/gpu-run quality -- "$@"; }
stamp() { date -u +%FT%TZ; }
case ${1:?stage} in
  pull)
    t0=$(date +%s)
    # (no GPU in a download: no lock)
    docker run --rm "${args[@]}" $IMG $E pull "$MODEL" 2>&1 | tail -n 3
    echo "$(stamp) pull $MODEL: $(($(date +%s) - t0)) s" | tee -a "$QW/out/times.txt" ;;
  prepare)
    lv=${2:?level}; t0=$(date +%s)
    locked docker run --rm --gpus all "${args[@]}" $IMG $E prepare "$MODEL:$lv" > "$QW/out/prepare-$tag-$lv.log" 2>&1; rc=$?
    tail -n 5 "$QW/out/prepare-$tag-$lv.log"
    echo "$(stamp) prepare $MODEL:$lv rc=$rc: $(($(date +%s) - t0)) s" | tee -a "$QW/out/times.txt" ;;
  measure)
    lv=${2:?level}; again=${3:+-$3}
    # (one locked run: this script again under the queue's lock)
    [ -n "${LOCKED:-}" ] || exec env LOCKED=1 ~/bin/gpu-run quality -- bash "$0" measure "$lv" ${3:-}
    # (the card's memory every 2 s, and the log of the server `quality` starts, copied every 5 s: the suite deletes it when it ends)
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$QW/out/mem-$tag-$lv$again.txt" & smi=$!
    (while sleep 5; do cp "$QW"/tmp/glyd-bench-*/server.log "$QW/out/serve-$tag-$lv$again.log" 2> /dev/null; done) & cpy=$!
    t0=$(date +%s)
    docker run --rm --gpus all "${args[@]}" $IMG $E quality "$MODEL:$lv" --out "$QW/out/q-$tag-$lv$again.json" 2> "$QW/out/q-$tag-$lv$again.err"; rc=$?
    kill $smi $cpy
    tail -n 8 "$QW/out/q-$tag-$lv$again.err"
    echo "$(stamp) quality $MODEL:$lv$again rc=$rc: $(($(date +%s) - t0)) s" | tee -a "$QW/out/times.txt" ;;
  cards)
    for lv in kestrel linnet wren; do
      ctr "${args[@]}" $IMG $E quality --card "$QW/out/q-$tag-penguin.json" "$QW/out/q-$tag-$lv.json" --out "$QW/out/card-$tag-$lv.json" 2>&1 | tee "$QW/out/card-$tag-$lv.txt"
      echo "exit ${PIPESTATUS[0]}" | tee -a "$QW/out/card-$tag-$lv.txt"
    done
    # (the suite's own floor: a second measurement of penguin held to kestrel's bar against the first)
    if [ -f "$QW/out/q-$tag-penguin-again.json" ]; then
      ctr "${args[@]}" $IMG $E quality --card "$QW/out/q-$tag-penguin.json" "$QW/out/q-$tag-penguin-again.json" --bar kestrel --out "$QW/out/card-$tag-penguin-again.json" 2>&1 | tee "$QW/out/card-$tag-penguin-again.txt"
    fi
    ctr "${args[@]}" $IMG $E quality --table "$QW/out/card-$tag-kestrel.json" "$QW/out/card-$tag-linnet.json" "$QW/out/card-$tag-wren.json" > "$QW/out/table-$tag.md" 2>&1
    cat "$QW/out/table-$tag.md" ;;
esac
