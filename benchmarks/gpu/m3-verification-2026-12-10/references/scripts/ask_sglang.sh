#!/bin/bash
# ask.sh for SGLang's own /generate route, the prompts given as token ids (every prompt of the file an array of ids): the same two files.
# usage: ask_sglang.sh URL MODEL PROMPTS OUT [TOPK] [NEW]
set -euo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; OUT=$4; K=${5:-5}; NEW=${6:-64}
: > "$OUT.ids.jsonl"; : > "$OUT.gen.jsonl"; : > "$OUT.raw.jsonl"
while IFS= read -r line; do
  id=$(jq -r .id <<< "$line")
  req=$(jq -c --argjson k "$K" --argjson n "$NEW" \
    '{input_ids:.prompt, sampling_params:{temperature:0, max_new_tokens:$n}, return_logprob:true, top_logprobs_num:$k, logprob_start_len:-1}' <<< "$line")
  reply=$(curl -sS --max-time 600 -H 'Content-Type: application/json' -d "$req" "$URL/generate")
  jq -c --arg id "$id" '{id:$id,reply:.}' <<< "$reply" >> "$OUT.raw.jsonl"
  jq -c --arg id "$id" --argjson p "$(jq -c .prompt <<< "$line")" '{id:$id, prompt_ids:$p, prompt_tokens:.meta_info.prompt_tokens, usage_same:(.meta_info.prompt_tokens == ($p|length))}' <<< "$reply" >> "$OUT.ids.jsonl"
  jq -c --arg id "$id" '.meta_info as $m
    | {id:$id, finish:($m.finish_reason.type // $m.finish_reason), ids:[$m.output_token_logprobs[] | .[1]],
       top:[range(0; $m.output_token_logprobs|length) as $i
            | [[$m.output_token_logprobs[$i][1], $m.output_token_logprobs[$i][0]]] + [$m.output_top_logprobs[$i][] | [.[1], .[0]]] | unique_by(.[0]) | sort_by(-.[1])]}' <<< "$reply" >> "$OUT.gen.jsonl"
done < "$PROMPTS"
