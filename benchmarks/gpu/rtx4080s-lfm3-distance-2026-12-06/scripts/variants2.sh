#!/bin/bash
# After variants.sh: a bf16 reader's other points one at a time on top of the engine's (the convolution's u, and so its kept state, in bf16; the
# convolution's sum; the activation before its product; the norms rounded before their weight as well), then the traced runs on four of the text's
# sequences (11, 12, 1 and 14), then the rule's sequences. usage: variants2.sh
set -uo pipefail
W=${W:?the work directory on the machine}; export W CPUS=5
A="--users 15 --tokens 16 --prompt-tokens 64"; S=GLYD_REF_SEQS=/w/out/text.txt
E=res,pre,post,prod,cy,m,final,head; TORCH=res,pretwice,posttwice,prod,cu,cconv,cy,act,m,finaltwice,head
while pgrep -f scripts/variants.sh > /dev/null; do sleep 5; done
{
  echo "t-eng.cu|GLYD_REF_ROUND=$E,cu"
  echo "t-eng.cconv|GLYD_REF_ROUND=$E,cconv"
  echo "t-eng.act|GLYD_REF_ROUND=$E,act"
  echo "t-eng.twice|GLYD_REF_ROUND=res,pretwice,posttwice,prod,cy,m,finaltwice,head"
  echo "t-eng.cu.cconv|GLYD_REF_ROUND=$E,cu,cconv"
} | xargs -P 5 -I{} bash -c 'j="{}"; $W/scripts/refvar.sh "${j%%|*}" "'"$A"'" '$S' ${j#*|}'
A4="--users 4 --tokens 16 --prompt-tokens 64"; S4=GLYD_REF_SEQS=/w/out/trace4.txt
{
  echo "x-f32|GLYD_REF_F32=all GLYD_REF_TRACE=/w/out/x-f32/trace"
  echo "x-eng|GLYD_REF_ROUND=$E GLYD_REF_TRACE=/w/out/x-eng/trace"
  echo "x-torch|GLYD_REF_ROUND=$TORCH GLYD_REF_TRACE=/w/out/x-torch/trace"
  echo "x-eng.cu|GLYD_REF_ROUND=$E,cu GLYD_REF_TRACE=/w/out/x-eng.cu/trace"
} | xargs -P 4 -I{} bash -c 'j="{}"; $W/scripts/refvar.sh "${j%%|*}" "'"$A4"'" '$S4' ${j#*|}'
# the rule's sequences: the reference as described on its own choices, then its tokens given to the others
AR="--users 16 --tokens 8 --prompt-tokens 100"
$W/scripts/refvar.sh r-desc "$AR"
$W/scripts/py.sh ruleseqs.py r-desc 16 8 100 128000 rule.txt
SR=GLYD_REF_SEQS=/w/out/rule.txt
{
  echo "r-f32|GLYD_REF_F32=all"
  echo "r-eng|GLYD_REF_ROUND=$E"
  echo "r-torch|GLYD_REF_ROUND=$TORCH"
  echo "r-desc2|"
} | xargs -P 4 -I{} bash -c 'j="{}"; $W/scripts/refvar.sh "${j%%|*}" "'"$AR"'" '$SR' ${j#*|}'
echo "variants2 done $(date -u +%T)" >> $W/out/steps.log
