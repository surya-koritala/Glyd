#!/bin/bash
# LFM3-1.7B's quantized GGUF files, each read by Glyd (decoded, held as bf16, at the penguin level) and by llama.cpp from the same file: `fit` of each
# file, a server of each engine asked the same prompts greedily with the repetition penalty off (the file's default is 1.1), Glyd's
# /v1/glyd/info and its Ollama list kept. Every chat is asked with the template's thinking turned off in both engines.
# usage: all.sh QUANT...   (LFM3-1.7B-QUANT.gguf in $W/gguf; the runs are glyd-QUANT and llama-QUANT)
set -uo pipefail
W=${W:?the work directory on the machine}
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
for q in "$@"; do
  GGUF=/w/gguf/LFM3-1.7B-$q.gguf
  bash $W/fit.sh $GGUF > $W/out/fit-$q.txt 2>&1
  AFTER_READY="{ curl -s http://127.0.0.1:8392/v1/glyd/info | jq '{model: (.model | del(.files)), level, precision}'; curl -s http://127.0.0.1:8392/api/tags | jq -c '[.models[].name]'; } > $W/out/info-$q.json 2>&1" \
    EXTRA='{"repetition_penalty":1.0}' bash $W/session.sh glyd-$q glyd $GGUF:penguin --users 1 --ctx 8192 --no-draft
  EXTRA='{"repeat_penalty":1.0,"presence_penalty":0,"frequency_penalty":0}' bash $W/session.sh llama-$q llama $GGUF -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0
done
# a directory of the files: the one taken where none is named, and one named by its quantization
bash $W/fit.sh /w/gguf /w/gguf:Q5_K_M 2>&1 | grep '^\$\|^glyd: .*holds\|^/w/home\|^exit\|^Error\|^Fix' > $W/out/fit-dir.txt
echo all-done > $W/out/all.done
