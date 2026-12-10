#!/bin/bash
# ask.sh for SGLang's own route (POST /generate): each prompt of token ids sent as input_ids, greedy, NEW tokens, the K likeliest tokens' log-probabilities
# at each place; written in ask.sh's form (OUT.ids.jsonl, OUT.gen.jsonl, OUT.raw.jsonl), so compare.sh and stats.sh read it as they read the others.
# usage: ask_sglang.sh URL PROMPTS OUT [TOPK] [NEW]     (PROMPTS: mkids.sh's form, each prompt an array of ids)
set -euo pipefail
URL=$1; PROMPTS=$2; OUT=$3; K=${4:-5}; NEW=${5:-64}
: > "$OUT.ids.jsonl"; : > "$OUT.gen.jsonl"; : > "$OUT.raw.jsonl"
while IFS= read -r line; do
  id=$(jq -r .id <<< "$line")
  req=$(jq -c --argjson k "$K" --argjson n "$NEW" '{input_ids:.prompt,sampling_params:{temperature:0,max_new_tokens:$n},return_logprob:true,top_logprobs_num:$k,logprob_start_len:-1}' <<< "$line")
  reply=$(curl -sS --max-time 600 -H 'Content-Type: application/json' -d "$req" "$URL/generate")
  jq -c --arg id "$id" '{id:$id,reply:.}' <<< "$reply" >> "$OUT.raw.jsonl"
  jq -c --arg id "$id" '{id:$id,prompt_ids:.prompt}' <<< "$line" >> "$OUT.ids.jsonl"
  jq -c --arg id "$id" '.meta_info as $m
    | {id:$id, finish:($m.finish_reason.type // $m.finish_reason), ids:[$m.output_token_logprobs[] | .[1]],
       top:[range(0; $m.output_token_logprobs|length) as $i
            | [[$m.output_token_logprobs[$i][1], $m.output_token_logprobs[$i][0]]] + [$m.output_top_logprobs[$i][] | [.[1], .[0]]] | unique_by(.[0]) | sort_by(-.[1])]}' <<< "$reply" >> "$OUT.gen.jsonl"
done < "$PROMPTS"
