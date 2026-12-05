#!/bin/bash
# Every comparison of the pairs given: the pairs' totals (stats.sh), then each pair prompt by prompt (compare.sh).
# usage: summary_pairs.sh OUT_DIR "A B"... > compare.txt    (a run that is not there is left out)
set -euo pipefail
D=$1; shift; H=$(dirname "$0"); pairs=("$@")
have() { [ -s "$D/$1.gen.jsonl" ] && [ -s "$D/$2.gen.jsonl" ]; }
echo "## Over all prompts"
echo "A | B | prompt ids same | all made tokens same | likeliest same / places compared | log-probabilities compared | mean abs difference | median | 99th percentile | largest"
for p in "${pairs[@]}"; do set -- $p; have $1 $2 && bash $H/stats.sh $D/$1 $D/$2; done
for p in "${pairs[@]}"; do
  set -- $p
  have $1 $2 || continue
  echo; echo "## $1 (A) against $2 (B)"; bash $H/compare.sh $D/$1 $D/$2 | column -t -s $'\t'
done
