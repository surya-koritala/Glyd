#!/bin/bash
# The prompts of the record, each image a data: URL: the two pictures of printed text (a note the processor does not slice; a page it cuts into
# slices), the shapes and the photograph of the fixed set (benchmarks/gpu/vision-granite-2026-12-05: one not sliced, one in 2 x 2), two images in
# one message, an image in a later turn, and a prompt of text alone.
# usage: mkprompts.sh IMAGE_DIR OUT
set -euo pipefail
D=$1
url() { case "$1" in *.jpg) printf 'data:image/jpeg;base64,%s' "$(base64 -w0 "$D/$1")";; *) printf 'data:image/png;base64,%s' "$(base64 -w0 "$D/$1")";; esac; }
url note.png > "$2.u1"; url page.png > "$2.u2"; url shapes.png > "$2.u3"; url photo.jpg > "$2.u4"
one() { jq -cn --arg id "$1" --rawfile u "$2" --arg t "$3" '{id:$id,kind:"chat",messages:[{role:"user",content:[{type:"image_url",image_url:{url:$u}},{type:"text",text:$t}]}]}'; }
{
  one note "$2.u1" "Read the text in this image."
  one page "$2.u2" "Read the text in this image."
  one shapes "$2.u3" "Describe this image in one sentence."
  one photo "$2.u4" "Describe this image in one sentence."
  jq -cn --rawfile a "$2.u1" --rawfile b "$2.u3" '{id:"two-images",kind:"chat",messages:[{role:"user",content:[{type:"image_url",image_url:{url:$a}},{type:"image_url",image_url:{url:$b}},{type:"text",text:"What is the total on the first image?"}]}]}'
  jq -cn --rawfile a "$2.u1" '{id:"later-turn",kind:"chat",messages:[{role:"user",content:[{type:"text",text:"I will show you a receipt."}]},{role:"assistant",content:[{type:"text",text:"Please send it."}]},{role:"user",content:[{type:"image_url",image_url:{url:$a}},{type:"text",text:"What is the date on it?"}]}]}'
  jq -cn '{id:"text-only",kind:"chat",messages:[{role:"user",content:[{type:"text",text:"What is OCR? Answer in one sentence."}]}]}'
} > "$2"
rm -f "$2.u1" "$2.u2" "$2.u3" "$2.u4"
