#!/bin/bash
# The same picture and question through the three APIs of one served model, greedy, 64 tokens: the OpenAI chat API (an image_url part), the Anthropic
# Messages API (an image block of base64) and Ollama's chat API (`images`, base64 beside the message's text). Each reply's text and its prompt's
# token count as that API reports it.
# usage: routes.sh URL MODEL IMAGE OUT      (IMAGE a PNG)
set -euo pipefail
URL=$1; MODEL=$2; IMG=$3; OUT=$4
Q="What shapes are in this picture, and what colour is each? Answer in one sentence."
B=$(base64 -w0 "$IMG")
jq -cn --arg m "$MODEL" --arg b "$B" --arg q "$Q" \
  '{model:$m,temperature:0,max_tokens:64,messages:[{role:"user",content:[{type:"image_url",image_url:{url:("data:image/png;base64,"+$b)}},{type:"text",text:$q}]}]}' \
  | curl -sS --max-time 600 -H 'Content-Type: application/json' -d @- "$URL/v1/chat/completions" \
  | jq -c '{api:"openai", prompt_tokens:.usage.prompt_tokens, text:.choices[0].message.content}' > "$OUT"
jq -cn --arg m "$MODEL" --arg b "$B" --arg q "$Q" \
  '{model:$m,temperature:0,max_tokens:64,messages:[{role:"user",content:[{type:"image",source:{type:"base64",media_type:"image/png",data:$b}},{type:"text",text:$q}]}]}' \
  | curl -sS --max-time 600 -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -d @- "$URL/v1/messages" \
  | jq -c '{api:"anthropic", prompt_tokens:.usage.input_tokens, text:([.content[] | select(.type=="text") | .text] | join(""))}' >> "$OUT"
jq -cn --arg m "$MODEL" --arg b "$B" --arg q "$Q" \
  '{model:$m,stream:false,options:{temperature:0,num_predict:64},messages:[{role:"user",content:$q,images:[$b]}]}' \
  | curl -sS --max-time 600 -H 'Content-Type: application/json' -d @- "$URL/api/chat" \
  | jq -c '{api:"ollama", prompt_tokens:.prompt_eval_count, text:.message.content}' >> "$OUT"
cat "$OUT"
