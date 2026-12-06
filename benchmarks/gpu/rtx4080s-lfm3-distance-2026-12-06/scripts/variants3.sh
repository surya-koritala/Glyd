#!/bin/bash
# After variants2.sh. (a) Sixteen bf16 readers of four of the text's sequences (11, 12, 1, 14): the engine's rounding points with every subset of a bf16
# reader's other four (cu: the convolution's u and kept state in bf16; cconv: the convolution's sum; act: the activation before its product; twice: the
# norms rounded before their weight as well). (b) The reference's rows for the engine's other runs: sequence 11 alone, the text's sequences in the
# reverse order. usage: variants3.sh
set -uo pipefail
W=${W:?the work directory on the machine}; export W CPUS=5
while pgrep -f scripts/variants2.sh > /dev/null; do sleep 5; done
A4="--users 4 --tokens 16 --prompt-tokens 64"; S4=GLYD_REF_SEQS=/w/out/trace4.txt
for m in $(seq 0 15); do
  n=s; p=res,prod,cy,m,head
  [ $((m & 1)) -ne 0 ] && { p=$p,cu; n=$n.cu; }
  [ $((m & 2)) -ne 0 ] && { p=$p,cconv; n=$n.cconv; }
  [ $((m & 4)) -ne 0 ] && { p=$p,act; n=$n.act; }
  if [ $((m & 8)) -ne 0 ]; then p=$p,pretwice,posttwice,finaltwice; n=$n.twice; else p=$p,pre,post,final; fi
  echo "$n|GLYD_REF_ROUND=$p"
done | xargs -P 6 -I{} bash -c 'j="{}"; $W/scripts/refvar.sh "${j%%|*}" "'"$A4"'" '$S4' ${j#*|}'
tac $W/out/text.txt > $W/out/text-rev.txt
$W/scripts/refvar.sh q-seq11 "--users 1 --tokens 16 --prompt-tokens 64" GLYD_REF_SEQS=/w/out/seq11.txt GLYD_REF_F32=all &
$W/scripts/refvar.sh t-rev "--users 15 --tokens 16 --prompt-tokens 64" GLYD_REF_SEQS=/w/out/text-rev.txt GLYD_REF_F32=all &
wait
echo "variants3 done $(date -u +%T)" >> $W/out/steps.log
