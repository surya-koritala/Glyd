#!/bin/bash
# The model's own likelihood of a text under two tokenizations of it: each prompt's token ids as each of two runs fed them (ask.sh's IDS files) are
# sent as the prompt itself, with the log-probability of each of the prompt's tokens asked for (prompt_logprobs); the sum over the tokens after the
# first is the text's log-likelihood under that tokenization, in nats. The same text, so the two sums compare: the tokenization the model was trained
# with gives the larger.
# usage: toklik.sh URL MODEL A.ids.jsonl B.ids.jsonl PROMPT_ID...
set -euo pipefail
URL=$1; MODEL=$2; A=$3; B=$4; shift 4
echo -e "prompt\ttokens_a\tnats_a\tnats_per_token_a\ttokens_b\tnats_b\tnats_per_token_b"
for id in "$@"; do
  row="$id"
  for f in "$A" "$B"; do
    req=$(jq -c --arg id "$id" --arg m "$MODEL" 'select(.id == $id) | {model:$m, prompt:.prompt_ids, max_tokens:1, temperature:0, prompt_logprobs:1}' "$f")
    out=$(curl -sS --max-time 600 -H 'Content-Type: application/json' -d "$req" "$URL/v1/completions")
    row+=$(jq -r --argjson ids "$(jq -c '.prompt' <<< "$req")" '
      (.choices[0].prompt_logprobs // error("no prompt_logprobs: " + (.|tostring|.[0:300]))) as $p
      | [range(1; $ids|length) | $p[.][($ids[.]|tostring)].logprob] as $l
      | "\t\($ids|length)\t\($l|add)\t\(($l|add) / ($l|length))"' <<< "$out")
  done
  echo -e "$row"
done
