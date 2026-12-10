#!/bin/bash
# One quantized release's comparison file: the token ids each engine makes of the eight prompts, then every pair's totals and prompt-by-prompt
# lines (summary_pairs.sh; a run that is not there is left out):
#   the reference on the quantized release against itself (a second pass of the same ids; float32 or float16 against bf16 where it ran so),
#   Glyd on the quantized release against the reference(s) on it,
#   each engine on the quantized release against the same engine on its family's bf16 release (the same ids), and the two engines on the bf16 release.
# usage: report.sh KEY BASEKEY [REF] > compare-KEY.txt     (REF: vllm (default) or sgl)
set -uo pipefail
W=${W:?the work directory}; K=$1; B=$2; R=${3:-vllm}; D=$W/out
echo "# $K (bf16 release: $B; reference: $R)"
echo; echo "## The token ids each engine makes of the eight prompts (A: Glyd, B: the reference; /tokenize)"
[ -s $D/$K-glyd.tok.jsonl ] && [ -s $D/$K-$R-bf16.tok.jsonl ] && bash $W/tokcmp.sh $D/$K-glyd.tok.jsonl $D/$K-$R-bf16.tok.jsonl | column -t -s $'\t'
echo
bash $W/summary_pairs.sh $D "$K-$R-bf16 $K-$R-bf16-again" "$K-sgl-bf16 $K-sgl-bf16-again" "$K-$R-f32 $K-$R-bf16" "$K-vllm-f16 $K-vllm-bf16" "$K-vllm-bf16 $K-sgl-bf16" \
  "$K-$R-bf16 $K-glyd" "$K-$R-f32 $K-glyd" "$K-vllm-f16 $K-glyd" "$K-sgl-bf16 $K-glyd" \
  "$B-$R-bf16 $K-$R-bf16" "$B-glyd $K-glyd" "$B-$R-bf16 $B-glyd" "$B-$R-f32 $B-$R-bf16" "$B-$R-f32 $B-glyd" "$B-$R-bf16 $K-glyd"
