#!/bin/bash
# Each completion prompt asked with no sampling field at all but a seed: what the model's own defaults make (a release's generation_config.json's,
# a GGUF file's general.sampling.*). One line a prompt: its id, the reply's token count, finish reason and text.
# usage: defaults.sh URL MODEL PROMPTS [NEW] [SEED]
set -euo pipefail
URL=$1; MODEL=$2; PROMPTS=$3; NEW=${4:-48}; SEED=${5:-7}
while IFS= read -r line; do
  req=$(jq -c --arg m "$MODEL" --argjson n "$NEW" --argjson s "$SEED" '{model:$m,prompt:.prompt,max_tokens:$n,seed:$s}' <<< "$line")
  curl -sS --max-time 600 -H 'Content-Type: application/json' -d "$req" "$URL/v1/completions" \
    | jq -c --arg id "$(jq -r .id <<< "$line")" '{id:$id, made:.usage.completion_tokens, finish:.choices[0].finish_reason, text:.choices[0].text}'
done < "$PROMPTS"
