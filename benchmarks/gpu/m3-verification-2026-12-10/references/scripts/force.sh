#!/bin/bash
# Nanbeige, c-long: where Glyd and llama.cpp part late (places 52 to 62), each engine given the prompt and Glyd's own first K made tokens as one
# prompt, one token asked (its five likeliest): the same ids at the same place in every engine, read by a prompt's pass. Then llama.cpp's float32
# run again with a float32 KV cache (its default cache is f16) on all eight prompts, for Nanbeige and Domyn Edge.
# usage: force.sh [sglang]      (with "sglang": only SGLang's session, once its image is back on the machine)
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
q() { ~/bin/gpu-run refs -- bash $W/session.sh "$@"; }
jq -c --slurpfile g out/nanb-glyd-ids.gen.jsonl 'select(.id == "c-long") | .prompt as $ids | ($g[] | select(.id == "c-long") | .ids) as $made
  | [0, 26, 50, 51, 52, 53, 56, 60, 61, 62, 63][] as $k | {id:"c-long@\($k)", kind:"completion", prompt:($ids + $made[0:$k])}' prompts-nanb-ids.jsonl \
  > prompts-nanb-force.jsonl
G=/w/gguf/nanbeige4.2-3b; F=$W/prompts-nanb-force.jsonl
if [ "${1:-}" = sglang ]; then
  SNAP=/w/$(ls -d hub/models--Nanbeige--Nanbeige4.2-3B/snapshots/*)
  NEW=1 q nanbf-sglang sglang $SNAP "nanbf-sglang=$F" --dtype bfloat16 --mem-fraction-static 0.8 --context-length 4096 --disable-radix-cache
  exit
fi
NEW=1 q nanbf-glyd glyd Nanbeige/Nanbeige4.2-3B:penguin "nanbf-glyd=$F" --users 1 --ctx 4096 --no-draft
NEW=1 q nanbf-llama llama $G-bf16.gguf "nanbf-llama=$F" -ngl 99 -c 4096 -np 1
NEW=1 q nanbf-llama-f32kv llama $G-f32.gguf "nanbf-llama-f32kv=$F" -ngl 15 -c 4096 -np 1 -ctk f32 -ctv f32 -fa off
q nanb-llama-f32kv llama $G-f32.gguf "nanb-llama-f32kv=$W/prompts-nanb-ids.jsonl" -ngl 15 -c 4096 -np 1 -ctk f32 -ctv f32 -fa off
D=/w/gguf/domyn-edge-teacher-if-delooped
q domyn-ref-f32kv llama $D-f32.gguf "domyn-ref-f32kv=$W/prompts-domyn-ids.jsonl" -ngl 24 -c 4096 -np 1 -ctk f32 -ctv f32 -fa off
echo done > $W/out/force.done
