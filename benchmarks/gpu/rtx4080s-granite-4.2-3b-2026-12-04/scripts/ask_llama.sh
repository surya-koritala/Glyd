#!/bin/bash
# ask.sh for llama.cpp's server: the same requests and the same two files. llama.cpp gives each made token's id in its log-probabilities and renders
# the chat template itself; the token ids it feeds are asked of it separately: the chat's text from /apply-template, then /tokenize of the text
# (special tokens added and parsed, as its chat endpoint does), and the count is held against the reply's usage.prompt_tokens (OUT.ids.jsonl: usage_same).
# usage: ask_llama.sh URL MODEL PROMPTS OUT [TOPK] [NEW] [EXTRA_JSON] [CHAT_EXTRA_JSON]
set -euo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; OUT=$4; K=${5:-5}; NEW=${6:-64}; EXTRA=${7:-'{}'}; CHATX=${8:-'{}'}
: > "$OUT.ids.jsonl"; : > "$OUT.gen.jsonl"; : > "$OUT.raw.jsonl"
post() { curl -sS --max-time 600 -H 'Content-Type: application/json' -d "$2" "$URL$1"; }
while IFS= read -r line; do
  kind=$(jq -r .kind <<< "$line")
  if [ "$kind" = chat ]; then
    path=/v1/chat/completions
    req=$(jq -c --arg m "$MODEL" --argjson k "$K" --argjson n "$NEW" --argjson x "$EXTRA" --argjson c "$CHATX" \
      '{model:$m,messages:.messages,temperature:0,max_tokens:$n,logprobs:true,top_logprobs:$k,seed:0,cache_prompt:false} + $x + $c' <<< "$line")
    text=$(post /apply-template "$(jq -c --argjson c "$CHATX" '{messages:.messages} + $c' <<< "$line")" | jq -c '{content:.prompt,add_special:true,parse_special:true}')
  else
    path=/v1/completions
    req=$(jq -c --arg m "$MODEL" --argjson k "$K" --argjson n "$NEW" --argjson x "$EXTRA" \
      '{model:$m,prompt:.prompt,temperature:0,max_tokens:$n,logprobs:$k,seed:0,cache_prompt:false} + $x' <<< "$line")
    text=$(jq -c '{content:.prompt,add_special:true,parse_special:true}' <<< "$line")
  fi
  toks=$(post /tokenize "$text")
  reply=$(post $path "$req")
  id=$(jq -r .id <<< "$line")
  jq -c --arg id "$id" '{id:$id,reply:.}' <<< "$reply" >> "$OUT.raw.jsonl"
  jq -c --arg id "$id" --argjson r "$(jq -c '.usage.prompt_tokens' <<< "$reply")" '{id:$id,prompt_ids:.tokens,usage_same:((.tokens|length) == $r)}' <<< "$toks" >> "$OUT.ids.jsonl"
  jq -c --arg id "$id" '.choices[0] as $c
    | {id:$id, finish:$c.finish_reason, ids:[$c.logprobs.content[] | .id],
       top:[$c.logprobs.content[] | [[.id, .logprob]] + [.top_logprobs[] | [.id, .logprob]] | unique_by(.[0]) | sort_by(-.[1])]}' <<< "$reply" >> "$OUT.gen.jsonl"
done < "$PROMPTS"
