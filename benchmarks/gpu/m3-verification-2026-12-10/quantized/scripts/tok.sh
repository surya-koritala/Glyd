#!/bin/bash
# The token ids a server makes of each prompt without running it (POST /tokenize, which Glyd and vLLM both serve): a chat through the model's
# template with the turn for the reply opened, a completion with the tokenizer's special tokens, as each engine makes them for a request.
# usage: tok.sh URL MODEL PROMPTS OUT.tok.jsonl      writes {id, ids}
set -euo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; OUT=$4
: > "$OUT"
while IFS= read -r line; do
  if [ "$(jq -r .kind <<< "$line")" = chat ]; then
    req=$(jq -c --arg m "$MODEL" '{model:$m,messages:.messages,add_generation_prompt:true}' <<< "$line")
  else
    req=$(jq -c --arg m "$MODEL" '{model:$m,prompt:.prompt,add_special_tokens:true}' <<< "$line")
  fi
  reply=$(curl -sS --max-time 120 -H 'Content-Type: application/json' -d "$req" "$URL/tokenize")
  jq -c --arg id "$(jq -r .id <<< "$line")" '{id:$id,ids:(.tokens // .ids // null),error:(.error // .message // null)}' <<< "$reply" >> "$OUT"
done < "$PROMPTS"
