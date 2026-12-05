#!/bin/bash
# LFM3-1.7B's sampling defaults, from the release and from its GGUF file: the prompts with the penalty turned off in the request (what is compared
# with llama.cpp at its repeat penalty of 1.0), and the completion prompts asked with no sampling field but a seed (defaults.sh).
# usage: [PEN={}] lfm3_defaults.sh SUFFIX   (the runs are lfm-release-SUFFIX and lfm-gguf-SUFFIX; their defaults in out/defaults-*.jsonl; PEN={}: the requests as ask.sh makes them, the penalty the model's own)
set -uo pipefail
W=${W:?the work directory on the machine}
S=$1
NONE='{"repetition_penalty":1.0}'
PEN=${PEN-$NONE}
REPO=LiquidAI/LFM3-1.7B
GGUF=/w/gguf/LFM3-1.7B-BF16.gguf
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
jq -c 'select(.kind == "completion" and .id != "c-long")' $W/prompts.jsonl > $W/prompts-cs.jsonl
for pair in "release $REPO:penguin" "gguf $GGUF:penguin"; do
  set -- $pair
  AFTER_READY="bash $W/defaults.sh http://127.0.0.1:8392 \$(curl -s http://127.0.0.1:8392/v1/models | jq -r '.data[0].id') $W/prompts-cs.jsonl > $W/out/defaults-lfm-$1-$S.jsonl 2>&1" \
    EXTRA="$PEN" bash $W/session.sh lfm-$1-$S glyd $2 --users 1 --ctx 8192 --no-draft
done
bash $W/fit.sh $GGUF > $W/out/fit-lfm-gguf-$S.txt 2>&1
