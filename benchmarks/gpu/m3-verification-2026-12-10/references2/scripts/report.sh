#!/bin/bash
# One release's comparison file: the token ids each engine makes of the eight prompts, then every pair's totals and prompt-by-prompt lines
# (summary_pairs.sh): the reference against itself (float32 against bf16: its own spread; bf16 against a second pass), then Glyd against each.
# usage: report.sh KEY > compare-KEY.txt
set -uo pipefail
W=${W:-/data/glyd-scratch/refcmp}; K=$1; D=$W/out
echo "# $K"
echo; echo "## The token ids each engine makes of the eight prompts (A: Glyd, B: vLLM; /tokenize)"
[ -s $D/$K-glyd.tok.jsonl ] && [ -s $D/$K-vllm-bf16.tok.jsonl ] && bash $W/tokcmp.sh $D/$K-glyd.tok.jsonl $D/$K-vllm-bf16.tok.jsonl | column -t -s $'\t'
echo
bash $W/summary_pairs.sh $D "$K-vllm-f32 $K-vllm-bf16" "$K-vllm-bf16 $K-vllm-bf16-again" "$K-vllm-f32 $K-glyd" "$K-vllm-bf16 $K-glyd"
