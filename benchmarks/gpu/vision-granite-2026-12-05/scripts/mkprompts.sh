#!/bin/bash
# The prompts of the record, each image a data: URL: two chats with one image, one of text alone, one with a larger JPEG, one with a picture of a
# photograph's statistics, one with two images, one whose image comes in a later turn, and the text prompt again with its content a plain string.
# Every other content is a list of parts: the release's template writes a list's parts and a string differently (a string after eight spaces),
# and vLLM hands the template a list whatever the request holds, so a string is one prompt in transformers and this engine and another in vLLM.
# usage: mkprompts.sh IMAGE_DIR OUT
set -euo pipefail
D=$1
url() { case "$1" in *.jpg) printf 'data:image/jpeg;base64,%s' "$(base64 -w0 "$D/$1")";; *) printf 'data:image/png;base64,%s' "$(base64 -w0 "$D/$1")";; esac; }
url shapes.png > "$2.u1"; url shapes-photo.jpg > "$2.u2"; url photo.jpg > "$2.u3"; url tall.png > "$2.u4"
one() { jq -cn --arg id "$1" --rawfile u "$2" --arg t "$3" '{id:$id,kind:"chat",messages:[{role:"user",content:[{type:"image_url",image_url:{url:$u}},{type:"text",text:$t}]}]}'; }
{
  one image-describe "$2.u1" "What shapes are in this picture, and what colour is each? Answer in one sentence."
  one image-count "$2.u1" "Which shape is furthest to the right, and what is along the bottom edge?"
  jq -cn '{id:"text-only",kind:"chat",messages:[{role:"user",content:[{type:"text",text:"Name three primary colours and one shape with three sides. Answer in one sentence."}]}]}'
  one image-large "$2.u2" "What shapes are in this picture, and what colour is each? Answer in one sentence."
  one photo "$2.u3" "Describe this picture in two sentences."
  jq -cn --rawfile a "$2.u1" --rawfile b "$2.u4" '{id:"two-images",kind:"chat",messages:[{role:"user",content:[{type:"image_url",image_url:{url:$a}},{type:"image_url",image_url:{url:$b}},{type:"text",text:"These two pictures show the same shapes. How do the pictures differ?"}]}]}'
  jq -cn --rawfile a "$2.u1" '{id:"later-turn",kind:"chat",messages:[{role:"user",content:[{type:"text",text:"Name the three primary colours of paint."}]},{role:"assistant",content:[{type:"text",text:"Red, yellow and blue."}]},{role:"user",content:[{type:"image_url",image_url:{url:$a}},{type:"text",text:"Which of those colours are in this picture, and on which shape?"}]}]}'
  jq -cn '{id:"text-string",kind:"chat",messages:[{role:"user",content:"Name three primary colours and one shape with three sides. Answer in one sentence."}]}'
} > "$2"
rm -f "$2.u1" "$2.u2" "$2.u3" "$2.u4"
