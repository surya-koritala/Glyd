#!/bin/bash
# ask.sh for llama.cpp's own /completion route, the prompts given as token ids (every prompt of the file an array of ids): the same two files.
# The log-probabilities are of the model's distribution before sampling (post_sampling_probs false); the prompt is not cached between requests.
# usage: ask_llama_ids.sh URL MODEL PROMPTS OUT [TOPK] [NEW]
set -euo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; OUT=$4; K=${5:-5}; NEW=${6:-64}
: > "$OUT.ids.jsonl"; : > "$OUT.gen.jsonl"; : > "$OUT.raw.jsonl"
while IFS= read -r line; do
  id=$(jq -r .id <<< "$line")
  req=$(jq -c --argjson k "$K" --argjson n "$NEW" \
    '{prompt:.prompt, n_predict:$n, temperature:0, n_probs:$k, cache_prompt:false, return_tokens:true, post_sampling_probs:false, seed:0}' <<< "$line")
  reply=$(curl -sS --max-time 600 -H 'Content-Type: application/json' -d "$req" "$URL/completion")
  jq -c --arg id "$id" '{id:$id,reply:.}' <<< "$reply" >> "$OUT.raw.jsonl"
  jq -c --arg id "$id" --argjson p "$(jq -c .prompt <<< "$line")" '{id:$id, prompt_ids:$p, prompt_tokens:.tokens_evaluated, usage_same:(.tokens_evaluated == ($p|length))}' <<< "$reply" >> "$OUT.ids.jsonl"
  jq -c --arg id "$id" '{id:$id, finish:.stop_type, ids:[.completion_probabilities[] | .id],
       top:[.completion_probabilities[] | [[.id, .logprob]] + [.top_logprobs[] | [.id, .logprob]] | unique_by(.[0]) | sort_by(-.[1])]}' <<< "$reply" >> "$OUT.gen.jsonl"
done < "$PROMPTS"
