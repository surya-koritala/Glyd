#!/bin/bash
# The quantized release against its family's bf16 release, both in Glyd at penguin, one server on the card at a time (gpu-run): each repo
# fetched by Glyd's own downloader on its first start (the quantized one decoded into the cache), the prompts asked greedily, then compared.
# usage: pair.sh BF16_REPO QUANT_REPO TAG
set -uo pipefail
W=${W:?the work directory}
BF=$1; Q=$2; T=$3
export GPU_LOCK=$W/own.lock CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}' EXTRA='{"repetition_penalty":1.0}'
INFO="{ curl -s http://127.0.0.1:8392/v1/glyd/info | jq '{info_version, model: (.model | del(.files)), level, precision}'; } > $W/out/info-$T.json 2>&1"
ONLINE=1 gpu-run qg -- env W=$W bash $W/session.sh bf16-$T glyd $BF:penguin --users 1 --ctx 8192 --no-draft
AFTER_READY="$INFO" ONLINE=1 gpu-run qg -- env W=$W bash $W/session.sh q-$T glyd $Q:penguin --users 1 --ctx 8192 --no-draft
bash $W/compare.sh $W/out/bf16-$T $W/out/q-$T > $W/out/compare-$T.txt 2>&1
bash $W/stats.sh $W/out/bf16-$T $W/out/q-$T > $W/out/stats-$T.txt 2>&1
echo pair-done > $W/out/pair-$T.done
