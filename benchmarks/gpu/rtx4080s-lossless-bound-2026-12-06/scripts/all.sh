#!/bin/bash
# The record's runs in order. W: the work directory on the machine (src/ the tree with scripts/measure.patch applied, out/ the sequences' files);
# GPU_LOCK: the lock file the users of the GPU share. The changed check (held.sh) ran from a second build, of the tree with the change and no patch.
set -uo pipefail
cd ${W:?the work directory on the machine}; : ${GPU_LOCK:?the lock file that the users of the GPU share}
G=ibm-granite/granite-4.2-3b; L=LiquidAI/LFM3-1.7B; N=microsoft/Aion-1.0-Instruct-2.3B
A="--users 16 --tokens 8 --prompt-tokens 100"; T="--tokens 16 --prompt-tokens 64"
scripts/build.sh main
for r in $G $L $N; do scripts/pull.sh $r; done
# Granite: the check as it failed, then on the text; transformers on both; the layer check on the text
scripts/ref.sh $G dense rule "$A"
scripts/ref.sh $G dense real "--users 16 $T" GLYD_REF_SEQS=/w/out/real16x50.txt
scripts/tf.sh $G rule 8
scripts/tf.sh $G real 16
scripts/kind.sh $G granite kind-real804 out/real804.txt 4
# the reference with its rounding points moved, on the rule's sequences; the engine with prompts one a pass
for v in all attn flash eager; do scripts/ref.sh $G dense rule-$v "$A" GLYD_REF_SEQS=/w/out/rule/seqs.txt GLYD_REF_F32=$v; done
scripts/ref.sh $G dense rule-bp0 "$A" GLYD_REF_SEQS=/w/out/rule/seqs.txt GLYD_ENGINE_BATCH_PREFILL=0
# the other releases: the rule's sequences and the text read by each tokenizer (retok.py), the reference as described and with every point f32
for m in lfm:$L aion:$N; do
  n=${m%%:*}; r=${m#*:}
  ${PYTHON:-python3} -I scripts/retok.py $(ls -d hub/models--ibm-granite--granite-4.2-3b/snapshots/*) out/real804.txt $(ls -d hub/models--$(echo $r | sed "s|/|--|")/snapshots/*) out/real15x50-$n.txt
  scripts/ref.sh $r "" $n-rule "$A"
  scripts/ref.sh $r "" $n-rule-all "$A" GLYD_REF_SEQS=/w/out/$n-rule/seqs.txt GLYD_REF_F32=all
  scripts/ref.sh $r "" $n-real "--users 15 $T" GLYD_REF_SEQS=/w/out/real15x50-$n.txt
done
scripts/ref.sh $L "" lfm-real-all "--users 15 $T" GLYD_REF_SEQS=/w/out/real15x50-lfm.txt GLYD_REF_F32=all
sed -n 12p out/real15x50-lfm.txt > out/lfm-seq11.txt
scripts/kind.sh $L lfm3 kind-lfm-seq11 out/lfm-seq11.txt 16
scripts/tables.sh
# the changed check (the second build)
for r in $G $N $L; do scripts/held.sh $r fix-$(basename $r) "$A"; done
