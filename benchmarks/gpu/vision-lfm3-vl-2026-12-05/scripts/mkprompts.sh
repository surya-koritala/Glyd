#!/bin/bash
# The prompts of the record: two chats with the image (a data: URL) and one of text alone (how far the two engines' text models are apart with no image).
# usage: mkprompts.sh IMAGE OUT
set -euo pipefail
B=$(base64 -w0 "$1")
{
  jq -cn --arg u "data:image/png;base64,$B" '{id:"image-describe",kind:"chat",messages:[{role:"user",content:[{type:"image_url",image_url:{url:$u}},{type:"text",text:"What shapes are in this picture, and what colour is each? Answer in one sentence."}]}]}'
  jq -cn --arg u "data:image/png;base64,$B" '{id:"image-count",kind:"chat",messages:[{role:"user",content:[{type:"image_url",image_url:{url:$u}},{type:"text",text:"Which shape is furthest to the right, and what is along the bottom edge?"}]}]}'
  jq -cn '{id:"text-only",kind:"chat",messages:[{role:"user",content:"Name three primary colours and one shape with three sides. Answer in one sentence."}]}'
} > "$2"
