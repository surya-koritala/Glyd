#!/bin/bash
# Every comparison of one model's runs: the pairs' totals (stats.sh), then each pair prompt by prompt (compare.sh).
# usage: summary.sh OUT_DIR TAG > compare-TAG.txt    (TAG: q3, q35, q8, g12, doc; a run that is not there is left out)
set -euo pipefail
D=$1; M=$2; H=$(dirname "$0")
have() { [ -s "$D/$1.gen.jsonl" ] && [ -s "$D/$2.gen.jsonl" ]; }
pairs=()
for ref in vllm-float32 vllm-bfloat16; do
  [ $ref = vllm-float32 ] && pairs+=("$M-vllm-float32 $M-vllm-bfloat16")
  for lv in penguin kestrel linnet wren; do pairs+=("$M-$ref $M-glyd-$lv"); done
done
for lv in kestrel linnet wren; do pairs+=("$M-glyd-penguin $M-glyd-$lv"); done
pairs+=("$M-glyd-kestrel $M-glyd-linnet" "$M-glyd-kestrel $M-glyd-wren" "$M-glyd-linnet $M-glyd-wren")
echo "## Over all prompts"
echo "A | B | prompt ids same | all made tokens same | likeliest same / places compared | log-probabilities compared | mean abs difference | median | 99th percentile | largest"
for p in "${pairs[@]}"; do set -- $p; have $1 $2 && bash $H/stats.sh $D/$1 $D/$2; done
for p in "${pairs[@]}"; do
  set -- $p
  have $1 $2 || continue
  echo; echo "## $1 (A) against $2 (B)"; bash $H/compare.sh $D/$1 $D/$2 | column -t -s $'\t'
done
