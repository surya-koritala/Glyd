#!/bin/bash
# The runs of this record in order, one engine on the card at a time, for each release: `fit` from the Hub (nothing downloaded); Glyd's server on
# the repo with the network on (its own downloader fetches the checkpoint, which is decoded into the cache, then served at penguin), its
# /v1/glyd/info kept; vLLM on the same snapshot; Glyd again with the network off (the decoded directory found). Chats are asked with the
# template's thinking off in both engines, the repetition penalty off.
# usage: all.sh REPO TAG [vLLM dtype]
set -uo pipefail
W=${W:?the work directory on the machine}
REPO=$1; T=$2; DT=${3:-bfloat16}
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}' EXTRA='{"repetition_penalty":1.0}'
ONLINE=1 bash $W/fit.sh $REPO > $W/out/fit-$T-hub.txt 2>&1
INFO="{ curl -s http://127.0.0.1:8392/v1/glyd/info | jq '{info_version, model: (.model | del(.files)), level, precision}'; } > $W/out/info-$T.json 2>&1"
AFTER_READY="$INFO" ONLINE=1 bash $W/session.sh glyd-$T glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
SNAP=/w/$(cd $W && ls -d hub/models--${REPO/\//--}/snapshots/* | head -1)
bash $W/fit.sh $REPO > $W/out/fit-$T-local.txt 2>&1
bash $W/session.sh vllm-$T vllm $SNAP --dtype $DT --gpu-memory-utilization 0.85 --max-model-len 8192 --max-logprobs 20
bash $W/session.sh glyd-$T-again glyd $REPO:penguin --users 1 --ctx 8192 --no-draft
echo all-done > $W/out/all-$T.done
