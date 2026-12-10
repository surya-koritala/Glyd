#!/bin/bash
# Nanbeige's second reference: llama.cpp (official image) on the GGUF files its converter wrote (convert.sh), bf16 twice and float32 (the layers
# that do not fit the card run on the CPU), given the token ids Glyd fed (pair.sh's prompts-nanb-ids.jsonl). SGLang has no float32 path (its RMS
# norm kernel refuses float32), so llama.cpp's float32 run is the float32 reference of this release.
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
G=/w/gguf/nanbeige4.2-3b; P=$W/prompts-nanb-ids.jsonl
q() { ~/bin/gpu-run refs -- bash $W/session.sh "$@"; }
[ -s out/nanb-llama.gen.jsonl ] || q nanb-llama llama $G-bf16.gguf "nanb-llama=$P" -ngl 99 -c 4096 -np 1
[ -s out/nanb-llama-again.gen.jsonl ] || q nanb-llama-again llama $G-bf16.gguf "nanb-llama-again=$P" -ngl 99 -c 4096 -np 1
[ -s out/nanb-llama-f32.gen.jsonl ] || q nanb-llama-f32 llama $G-f32.gguf "nanb-llama-f32=$P" -ngl 15 -c 4096 -np 1
bash $W/summary_pairs.sh $W/out "nanb-ref nanb-ref-again" "nanb-llama nanb-llama-again" "nanb-llama-f32 nanb-llama" "nanb-llama-f32 nanb-ref" \
  "nanb-ref nanb-llama" "nanb-ref nanb-glyd-ids" "nanb-llama nanb-glyd-ids" "nanb-llama-f32 nanb-glyd-ids" "nanb-glyd-text nanb-glyd-ids" > $W/out/compare-nanb-all.txt 2>&1
echo done > $W/out/nanb-llama.done
