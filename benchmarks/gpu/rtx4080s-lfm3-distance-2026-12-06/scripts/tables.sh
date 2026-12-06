#!/bin/bash
# The record's tables from the rows the runs wrote (kl2.py, trace.py, kindrows.py), into record/. usage: tables.sh   (in the work directory)
set -uo pipefail
cd ${W:?the work directory on the machine}; R=record; mkdir -p $R
K="scripts/py.sh kl2.py"; F=ref@t-f32; L=ll@ll-f32-text
{ echo "# LFM3-1.7B, 15 sequences of 50 tokens of the text (a prompt of 34, 16 rows each; seqs-text.txt). t-f32: the CPU reference, every rounding point f32. ll-f32-text, ll-bf16-text: llama.cpp on the F32 and on the BF16 GGUF file, on the CPU. e-text: the engine at penguin, the 15 prompts asked at once (e-text-2: the same run again); e-text-bp0: with GLYD_ENGINE_BATCH_PREFILL=0, a prompt a pass. t-desc: the CPU reference as described (its attention's points). t-eng: the reference rounding where the engine does (E: the residual after each add, each norm and post-norm once, every product's output, the convolution's gated value, the MLP's activated product, the final norm, the logits). t-eng.X: E and a bf16 reader's point X (cu: the convolution's u, and so its kept state, bf16; cconv: the convolution's sum; act: the activation before its product; twice: norms rounded before their weight too); t-torch: E and all four. t-eng-X: E with X lifted to f32 (res, pre, post, prod; cym: the convolution's gated value and the MLP's activated product; head: the final norm and the logits; attn: the attention's own). t-only-X: X alone. t-eng-bA-B: E in blocks A to B only (two blocks a layer), the final norm and the logits f32."
  $K 16 $F --seq --rows 11 $F:$L $L:$F $F:ll@ll-f32kv-text \
    $F:eng@e-text $L:eng@e-text $F:eng@e-text-bp0 $L:eng@e-text-bp0 eng@e-text:eng@e-text-bp0 eng@e-text:eng@e-text-2 \
    $F:ll@ll-bf16-text $L:ll@ll-bf16-text "$F:bf16($F)" $F:ref@t-desc $F:ref@t-eng $F:ref@t-eng.cu $F:ref@t-eng.cconv $F:ref@t-eng.cu.cconv $F:ref@t-eng.act $F:ref@t-eng.twice $F:ref@t-torch \
    ref@t-eng:eng@e-text ref@t-torch:eng@e-text ll@ll-bf16-text:eng@e-text ref@t-desc:eng@e-text ref@t-eng:ref@t-torch ref@t-eng:ll@ll-bf16-text \
    $F:ref@t-eng-res $F:ref@t-eng-pre $F:ref@t-eng-post $F:ref@t-eng-prod $F:ref@t-eng-cym $F:ref@t-eng-head $F:ref@t-eng-attn \
    $F:ref@t-only-res $F:ref@t-only-pre $F:ref@t-only-post $F:ref@t-only-prod $F:ref@t-only-cu \
    $F:ref@t-eng-b0-15 $F:ref@t-eng-b16-31 $F:ref@t-eng-b32-47; } > $R/kl-text.tsv 2>&1
F=ref@r-f32; L=ll@ll-f32-rule
{ echo "# LFM3-1.7B, the check's own 16 sequences (prompts of 6 to 100 tokens made by its rule, 8 rows each; seqs-rule.txt). Names as in kl-text.tsv, r- for t-; e-rule the engine with the 16 prompts asked at once."
  $K 8 $F --seq $F:$L $L:$F $F:eng@e-rule $L:eng@e-rule $F:ll@ll-bf16-rule $L:ll@ll-bf16-rule "$F:bf16($F)" $F:ref@r-desc2 $F:ref@r-eng $F:ref@r-torch ref@r-eng:eng@e-rule ref@r-desc2:eng@e-rule ll@ll-bf16-rule:eng@e-rule; } > $R/kl-rule.tsv 2>&1
F=ref@x-f32
{ echo "# LFM3-1.7B, four of the text's sequences (11, 12, 1 and 14, in that order: the columns of each sequence's mean), 16 rows each. Sixteen bf16 readers on the CPU reference: the engine's rounding points (s) with every subset of a bf16 reader's other four (cu, cconv, act, twice: kl-text.tsv); and the engine with the four prompts asked at once (e-trace4)."
  $K 16 $F --seq --rows 0 $(for d in $(ls -d out/s/ out/s.*/ | sort); do echo $F:ref@$(basename $d); done) $F:eng@e-trace4; } > $R/kl-four.tsv 2>&1
{ echo "# LFM3-1.7B, the text's sequence 11 in the engine's runs, against the CPU reference in f32 on the same tokens: alone (e-seq11), among four (e-trace4, first of kl-four.tsv's), among the 15 in the text's order (kl-text.tsv's e-text and e-text-bp0), among the 15 in the reverse order (e-rev: sequence 11 is its fourth, and each sequence's mean is listed in that order)"
  $K 16 ref@q-seq11 --rows 0 ref@q-seq11:eng@e-seq11
  $K 16 ref@t-rev --seq --rows 3 ref@t-rev:eng@e-rev; } > $R/kl-engine-runs.tsv 2>&1
scripts/py.sh trace.py x-f32/trace x-eng/trace trace4.txt 16 0 > $R/trace-seq11-engine-points.tsv
scripts/py.sh trace.py x-f32/trace x-eng/trace trace4.txt 16 2 > $R/trace-seq1-engine-points.tsv
scripts/py.sh trace.py x-f32/trace x-torch/trace trace4.txt 16 0 > $R/trace-seq11-all-points.tsv
for s in 11 1; do
  python3 -I scripts/kindrows.py out/k-seq$s.txt 34 > $R/layers-seq$s-engine.tsv
  grep -E "^(ok|FAIL|     lfm3|the worst|  [A-Z]|kindcheck|exit|[$])" out/k-seq$s.txt | cut -c1-330 > $R/kindcheck-seq$s.txt
done
c() { grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====\|docs.nvidia" "$1" | cut -c1-1500; }
for n in e-text e-text-bp0 e-rule e-seq11 e-rev e-trace4; do c out/$n.txt > $R/$n.txt; done
for n in ll-f32-text ll-f32kv-text ll-bf16-text ll-f32-rule ll-bf16-rule; do c out/$n.txt; done > $R/llama.txt
for f in $(ls out/t-*.txt out/r-*.txt out/x-*.txt out/s.txt out/s.*.txt out/q-*.txt); do c $f | cut -c1-420; done > $R/reference-runs.txt
cp out/steps.log $R/runs.log; cp out/pull.log $R/pull.log; cp out/rule.txt $R/seqs-rule.txt; cp out/text.txt $R/seqs-text.txt
wc -c $R/* | sort -n | tail -40
