#!/bin/bash
# Every comparison file of this part from the runs in $W/out (report.sh a release; Aion's and Cosmos3-Edge's pairs named here, their
# references' runs being named apart), into the directory given.
# usage: reports.sh OUT_DIR
set -uo pipefail
W=${W:?the work directory}; O=$1; D=$W/out; mkdir -p $O
for kb in "dnv dory" "dmx dory" "gmx gran" "dfp8 docl" "di8 docl"; do
  set -- $kb; bash $W/report.sh $1 $2 > $O/compare-$1.txt
done
{
  echo "# cnf4 (bf16 release: c3; reference: transformers with bitsandbytes, tf_ask.py: vLLM 0.35.0 has no bitsandbytes and SGLang 1.0.0 does not load"
  echo "# the release's NF4 head; vLLM and SGLang ran on the bf16 release)"
  echo; echo "## The token ids each engine makes of the eight prompts (A: Glyd on the NF4 release, B: vLLM on the bf16 release; /tokenize)"
  [ -s $D/cnf4-glyd.tok.jsonl ] && [ -s $D/c3-vllm-bf16.tok.jsonl ] && bash $W/tokcmp.sh $D/cnf4-glyd.tok.jsonl $D/c3-vllm-bf16.tok.jsonl | column -t -s $'\t'
  echo
  bash $W/summary_pairs.sh $D "cnf4-tf-bf16 cnf4-tf-bf16-again" "cnf4-tf-bf16 cnf4-glyd" \
    "c3-tf-bf16 cnf4-tf-bf16" "c3-glyd cnf4-glyd" "c3-vllm-bf16 cnf4-tf-bf16" "c3-vllm-bf16 cnf4-glyd" "c3-vllm-f32 cnf4-tf-bf16" "c3-vllm-f32 cnf4-glyd" \
    "c3-vllm-f32 c3-vllm-bf16" "c3-vllm-f32 c3-tf-bf16" "c3-vllm-f32 c3-glyd" "c3-vllm-bf16 c3-tf-bf16" "c3-vllm-bf16 c3-glyd" "c3-tf-bf16 c3-glyd" \
    "c3-vllm-bf16 c3-sgl-bf16" "c3-sgl-bf16 c3-glyd"
} > $O/compare-cnf4.txt
{
  echo "# aion (bf16 release: aionb; reference: vLLM reading each release as a Mellum checkpoint, aion_mellum.py: aionm the NVFP4 release, aionbm the bf16 one)"
  echo; echo "## The token ids each engine makes of the eight prompts (A: Glyd, B: the reference; /tokenize)"
  [ -s $D/aion-glyd.tok.jsonl ] && [ -s $D/aionm-vllm-bf16.tok.jsonl ] && bash $W/tokcmp.sh $D/aion-glyd.tok.jsonl $D/aionm-vllm-bf16.tok.jsonl | column -t -s $'\t'
  echo
  bash $W/summary_pairs.sh $D "aionm-vllm-bf16 aionm-vllm-bf16-again" "aionm-vllm-f16 aionm-vllm-bf16" "aionm-vllm-bf16 aion-glyd" "aionm-vllm-f16 aion-glyd" \
    "aionbm-vllm-bf16 aionm-vllm-bf16" "aionb-glyd aion-glyd" "aionbm-vllm-bf16 aionb-glyd" "aionbm-vllm-f32 aionbm-vllm-bf16" "aionbm-vllm-f32 aionb-glyd" \
    "aionbm-vllm-bf16 aion-glyd"
} > $O/compare-aion.txt
ls -la $O
