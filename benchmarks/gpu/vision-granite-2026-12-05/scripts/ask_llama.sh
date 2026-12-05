#!/bin/bash
# ask.sh for llama.cpp's server: the same files. Its chat reply names each token by id beside its text; the prompt's tokens are not returned (their count is,
# and the prompt as the template wrote it is asked of /apply-template and /tokenize: the image's place is the server's marker there).
# usage: ask_llama.sh URL MODEL PROMPTS OUT [TOPK] [NEW] [EXTRA_JSON] [CHAT_EXTRA_JSON]
set -euo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; OUT=$4; K=${5:-5}; NEW=${6:-64}; EXTRA=${7:-'{}'}; CHATX=${8:-'{}'}
: > "$OUT.ids.jsonl"; : > "$OUT.gen.jsonl"; : > "$OUT.raw.jsonl"
while IFS= read -r line; do
  id=$(jq -r .id <<< "$line")
  jq -c --arg m "$MODEL" --argjson k "$K" --argjson n "$NEW" --argjson x "$EXTRA" --argjson c "$CHATX" \
    '{model:$m,messages:.messages,temperature:0,max_tokens:$n,logprobs:true,top_logprobs:$k,seed:0,cache_prompt:false} + $x + $c' <<< "$line" > "$OUT.req.json"
  reply=$(curl -sS --max-time 600 -H 'Content-Type: application/json' -d @"$OUT.req.json" "$URL/v1/chat/completions")
  jq -c --arg id "$id" '{id:$id,reply:.}' <<< "$reply" >> "$OUT.raw.jsonl"
  jq -c '{messages:[.messages[] | {role, content:(if (.content|type) == "array" then [.content[] | select(.type == "text")] else .content end)}]}' <<< "$line" > "$OUT.req.json"
  text=$(curl -sS --max-time 60 -H 'Content-Type: application/json' -d @"$OUT.req.json" "$URL/apply-template" | jq -r .prompt)
  toks=$(jq -cn --arg t "$text" '{content:$t,add_special:false,parse_special:true}' | curl -sS --max-time 60 -H 'Content-Type: application/json' -d @- "$URL/tokenize" | jq -c .tokens)
  jq -c --arg id "$id" --arg t "$text" --argjson toks "$toks" '{id:$id,prompt_ids:null,prompt_tokens:.usage.prompt_tokens,text_template:$t,text_template_ids:$toks}' <<< "$reply" >> "$OUT.ids.jsonl"
  jq -c --arg id "$id" '.choices[0] as $c
    | {id:$id, finish:$c.finish_reason, ids:[$c.logprobs.content[] | .id],
       top:[$c.logprobs.content[] | [[.id, .logprob]] + [.top_logprobs[] | [.id, .logprob]] | unique_by(.[0]) | sort_by(-.[1])]}' <<< "$reply" >> "$OUT.gen.jsonl"
done < "$PROMPTS"
rm -f "$OUT.req.json"
