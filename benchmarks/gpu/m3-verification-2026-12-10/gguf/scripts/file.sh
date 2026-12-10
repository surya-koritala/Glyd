#!/bin/bash
# The three servers of one quantized file, one after another (the caller holds the GPU lock): Glyd on the file, llama.cpp on the file, llama.cpp on its
# F32 rewrite. Glyd's /v1/glyd/info is kept. usage: file.sh NAME   ($W/gguf/NAME.gguf, $W/f32/NAME-F32.gguf; env as session.sh)
set -uo pipefail
W=${W:?the work directory on the machine}; n=$1
LEXTRA='{"repeat_penalty":1.0,"presence_penalty":0,"frequency_penalty":0}'
AFTER_READY="curl -s http://127.0.0.1:8392/v1/glyd/info | jq '{model: (.model | del(.files)), level, precision}' > $W/out/info-$n.json 2>&1" \
  EXTRA='{"repetition_penalty":1.0}' bash $W/session.sh glyd-$n glyd /w/gguf/$n.gguf:penguin --users 1 --ctx 8192 --no-draft
EXTRA=$LEXTRA bash $W/session.sh llama-$n llama /w/gguf/$n.gguf -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0
EXTRA=$LEXTRA bash $W/session.sh llama-f32-$n llama /w/f32/$n-F32.gguf -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0
