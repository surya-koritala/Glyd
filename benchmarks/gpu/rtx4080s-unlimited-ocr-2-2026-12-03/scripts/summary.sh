#!/bin/bash
# What the runs of out/ show, as the record keeps it. usage: summary.sh OUT_DIR RECORD_DIR
#   ids.tsv        each run's prompts: the ids fed (how many, the first and last four, the sha256 of the list as jq prints it) and the tokens made (how many, why it ended, the sha256)
#   made.jsonl     the tokens each level made for each prompt (the first run of the first start; ids.tsv shows the other runs made the same)
#   compare.txt    penguin against each lossy level and the lossy levels against each other (stats.sh, compare.sh)
#   chat.txt       the chat request's reply at each start
#   doc-time.txt   the streamed completions of each start (time.sh)
#   runs.log       each start's log (session.sh), the server's own lines after it
set -euo pipefail
D=$1; R=$2; H=$(dirname "$0")
STARTS="penguin-1 penguin-2 penguin-3-128 kestrel-1 kestrel-2 linnet-1 linnet-2 wren-1 wren-2"
sha() { shasum -a 256 | cut -c1-16; }
{
  echo -e "start\trun\tprompt\tprompt_ids\tfirst_four\tlast_four\tprompt_ids_sha256\tmade\tfinish\tmade_sha256"
  for s in $STARTS; do for r in a b; do for p in doc-200 doc-2k doc-9k; do
    ids=$(jq -c --arg p $p 'select(.id == $p) | .prompt_ids' $D/$s.$r.ids.jsonl); gen=$(jq -c --arg p $p 'select(.id == $p) | .ids' $D/$s.$r.gen.jsonl)
    echo -e "$s\t$r\t$p\t$(jq length <<< "$ids")\t$(jq -c '.[0:4]' <<< "$ids")\t$(jq -c '.[-4:]' <<< "$ids")\t$(sha <<< "$ids")\t$(jq length <<< "$gen")\t$(jq -r --arg p $p 'select(.id == $p) | .finish' $D/$s.$r.gen.jsonl)\t$(sha <<< "$gen")"
  done; done; done
} > "$R/ids.tsv"
for lv in penguin kestrel linnet wren; do jq -c --arg lv $lv '{level:$lv, prompt:.id, finish, made:.ids}' $D/$lv-1.a.gen.jsonl; done > "$R/made.jsonl"
{
  echo "## Over all prompts"
  echo "A | B | prompt ids same | all made tokens same | likeliest same / places compared | log-probabilities compared | mean abs difference | median | 99th percentile | largest"
  for p in "penguin kestrel" "penguin linnet" "penguin wren" "kestrel linnet" "kestrel wren" "linnet wren"; do set -- $p; bash $H/stats.sh $D/$1-1.a $D/$2-1.a; done
  for p in "penguin kestrel" "penguin linnet" "penguin wren" "kestrel linnet" "kestrel wren" "linnet wren"; do
    set -- $p; echo; echo "## $1-1.a (A) against $2-1.a (B)"; bash $H/compare.sh $D/$1-1.a $D/$2-1.a | column -t -s $'\t'
  done
} > "$R/compare.txt"
for s in $STARTS; do
  jq -c --arg s $s '{start:$s, finish:.choices[0].finish_reason, usage:.usage, prompt_ids:(.prompt_token_ids // .choices[0].prompt_token_ids),
    made_first_8:[.choices[0].logprobs.content[0:8][] | .token | sub("^token_id:";"") | tonumber],
    made_distinct:([.choices[0].logprobs.content[] | .token] | unique | length), content_first_60:.choices[0].message.content[0:60]}' $D/$s.chat.json
done > "$R/chat.txt"
for s in $STARTS; do echo "## $s"; cat $D/$s.time.tsv; done > "$R/doc-time.txt"
for s in $STARTS; do
  cat $D/$s.run.log
  echo "-- the server's lines:"
  grep -av 'NVIDIA Deep Learning Container License\|By pulling and using\|developer.nvidia.com/ngc\|A copy of this license\|Container image Copyright\|^CUDA Version\|^$\|^==========$\|^== CUDA ==$\|Packing .*%' $D/$s.serve.log
  echo
done > "$R/runs.log"
