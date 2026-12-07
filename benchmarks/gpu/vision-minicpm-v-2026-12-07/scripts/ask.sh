#!/bin/bash
# Sends each prompt to an OpenAI-compatible server (Glyd's, vLLM's) greedily and writes what came back in one form:
#   OUT.ids.jsonl  {id, prompt_ids}                       the token ids the engine fed
#   OUT.gen.jsonl  {id, ids:[...], top:[[[id,logprob]..]..]}  the tokens made and, at each, the likeliest tokens' log-probabilities (the chosen first if not among them)
# usage: ask.sh URL MODEL PROMPTS OUT [TOPK] [NEW] [EXTRA_JSON] [CHAT_EXTRA_JSON]   (the last into chat requests only: the template's options)
set -euo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; OUT=$4; K=${5:-5}; NEW=${6:-64}; EXTRA=${7:-'{}'}; CHATX=${8:-'{}'}
: > "$OUT.ids.jsonl"; : > "$OUT.gen.jsonl"; : > "$OUT.raw.jsonl"
while IFS= read -r line; do
  kind=$(jq -r .kind <<< "$line")
  if [ "$kind" = chat ]; then
    path=/v1/chat/completions
    req=$(jq -c --arg m "$MODEL" --argjson k "$K" --argjson n "$NEW" --argjson x "$EXTRA" --argjson c "$CHATX" \
      '{model:$m,messages:.messages,temperature:0,max_tokens:$n,logprobs:true,top_logprobs:$k,return_token_ids:true,return_tokens_as_token_ids:true,seed:0} + $x + $c' <<< "$line")
  else
    path=/v1/completions
    req=$(jq -c --arg m "$MODEL" --argjson k "$K" --argjson n "$NEW" --argjson x "$EXTRA" \
      '{model:$m,prompt:.prompt,temperature:0,max_tokens:$n,logprobs:$k,return_token_ids:true,return_tokens_as_token_ids:true,seed:0} + $x' <<< "$line")
  fi
  reply=$(curl -sS --max-time 600 -H 'Content-Type: application/json' -d @- "$URL$path" <<< "$req")
  id=$(jq -r .id <<< "$line")
  jq -c --arg id "$id" '{id:$id,reply:.}' <<< "$reply" >> "$OUT.raw.jsonl"
  jq -c --arg id "$id" '{id:$id,prompt_ids:(.prompt_token_ids // .choices[0].prompt_token_ids)}' <<< "$reply" >> "$OUT.ids.jsonl"
  jq -c --arg id "$id" 'def tid: sub("^token_id:";"") | tonumber;
    .choices[0] as $c
    | if $c.logprobs.content then
        {id:$id, finish:$c.finish_reason, ids:[$c.logprobs.content[] | .token | tid],
         top:[$c.logprobs.content[] | [[(.token|tid), .logprob]] + [.top_logprobs[] | [(.token|tid), .logprob]] | unique_by(.[0]) | sort_by(-.[1])]}
      else
        {id:$id, finish:$c.finish_reason, ids:[$c.logprobs.tokens[] | tid],
         top:[range(0; $c.logprobs.tokens|length) as $i
              | [[($c.logprobs.tokens[$i]|tid), $c.logprobs.token_logprobs[$i]]] + [$c.logprobs.top_logprobs[$i] | to_entries[] | [(.key|tid), .value]] | unique_by(.[0]) | sort_by(-.[1])]}
      end' <<< "$reply" >> "$OUT.gen.jsonl"
done < "$PROMPTS"
