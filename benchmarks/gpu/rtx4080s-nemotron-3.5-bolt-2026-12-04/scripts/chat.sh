#!/bin/bash
# One chat through the model's own template, left to end by itself (up to NEW tokens): how it ended, how many tokens, the last token ids made and
# the text's lengths. usage: chat.sh URL MODEL [NEW]
set -uo pipefail
URL=$1; MODEL=$2; NEW=${3:-1024}
for q in "What is 17 times 23? Answer with the number only." "Name three colours of the rainbow, one word each."; do
  req=$(jq -nc --arg m "$MODEL" --arg q "$q" --argjson n "$NEW" '{model:$m,messages:[{role:"user",content:$q}],temperature:0,max_tokens:$n,logprobs:true,top_logprobs:1,return_tokens_as_token_ids:true,seed:0}')
  curl -sS --max-time 1800 -H 'Content-Type: application/json' -d "$req" "$URL/v1/chat/completions" \
    | jq -c --arg q "$q" '{question:$q, finish:.choices[0].finish_reason, prompt_tokens:.usage.prompt_tokens, made:.usage.completion_tokens,
        last_ids:[.choices[0].logprobs.content[-4:][]?.token], content:(.choices[0].message.content // "" | .[0:200]),
        reasoning_chars:((.choices[0].message.reasoning_content // .choices[0].message.reasoning // "") | length), error:(.error // null)}'
done
