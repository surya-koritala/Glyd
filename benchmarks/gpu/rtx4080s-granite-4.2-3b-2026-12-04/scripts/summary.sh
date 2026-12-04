#!/bin/bash
# Every comparison of this record's runs: the pairs' totals (stats.sh), then each pair prompt by prompt (compare.sh).
# usage: summary.sh OUT_DIR > compare.txt    (a run that is not there is left out)
set -euo pipefail
D=$1; H=$(dirname "$0")
have() { [ -s "$D/$1.gen.jsonl" ] && [ -s "$D/$2.gen.jsonl" ]; }
pairs=("vllm-float32 vllm-bfloat16" "vllm-float32 llama-bf16" "vllm-bfloat16 llama-bf16")
for ref in vllm-float32 vllm-bfloat16 llama-bf16; do
  for b in glyd-penguin glyd-gguf; do pairs+=("$ref $b"); done
done
pairs+=("glyd-penguin glyd-penguin-again" "glyd-penguin glyd-penguin-quiet" "vllm-bfloat16 vllm-bfloat16-quiet" "llama-bf16 llama-bf16-quiet" "glyd-penguin glyd-gguf")
for ref in glyd-penguin vllm-bfloat16; do
  for lv in kestrel linnet wren; do pairs+=("$ref glyd-$lv"); done
done
echo "## Over all prompts"
echo "A | B | prompt ids same | all made tokens same | likeliest same / places compared | log-probabilities compared | mean abs difference | median | 99th percentile | largest"
for p in "${pairs[@]}"; do set -- $p; have $1 $2 && bash $H/stats.sh $D/$1 $D/$2; done
for p in "${pairs[@]}"; do
  set -- $p
  have $1 $2 || continue
  echo; echo "## $1 (A) against $2 (B)"; bash $H/compare.sh $D/$1 $D/$2 | column -t -s $'\t'
done
