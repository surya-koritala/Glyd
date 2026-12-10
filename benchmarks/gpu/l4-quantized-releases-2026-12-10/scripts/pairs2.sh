#!/bin/bash
# Each quantized release against its family's bf16 release, both in Glyd (the branch's build, target2) at penguin. The quantized repo is pulled
# first, outside the GPU lock (glyd pull: downloaded and decoded into the cache); each server then runs alone on the card (gpu-run), offline.
# usage: pairs2.sh "BF16 QUANT TAG BF16TAG" ...
set -uo pipefail
W=${W:?the work directory}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
export GPU_LOCK=$W/own.lock CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}' EXTRA='{"repetition_penalty":1.0}'
for p in "$@"; do
  set -- $p; BF=$1; Q=$2; T=$3; B=$4
  t0=$(date +%s)
  docker run --rm --name qg-pull -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub $IMG /w/target2/release/glyd-engine pull $Q > $W/out/pull-$T.log 2>&1
  echo "pull rc=$? in $(( $(date +%s) - t0 )) s" >> $W/out/pull-$T.log
  [ -f $W/out/bf16-$B.gen.jsonl ] || gpu-run qg -- env W=$W bash $W/session2.sh bf16-$B glyd $BF:penguin --users 1 --ctx 8192 --no-draft
  INFO="{ curl -s http://127.0.0.1:8392/v1/glyd/info | jq '{info_version, model: (.model | del(.files)), level, precision}'; } > $W/out/info-$T.json 2>&1"
  AFTER_READY="$INFO" gpu-run qg -- env W=$W bash $W/session2.sh q-$T glyd $Q:penguin --users 1 --ctx 8192 --no-draft
  bash $W/compare.sh $W/out/bf16-$B $W/out/q-$T > $W/out/compare-$T.txt 2>&1
  bash $W/stats.sh $W/out/bf16-$B $W/out/q-$T > $W/out/stats-$T.txt 2>&1
done
echo pairs2-done > $W/out/pairs2.done
