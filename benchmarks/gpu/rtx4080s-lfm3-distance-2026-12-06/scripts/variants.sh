#!/bin/bash
# The CPU reference's runs on the text's sequences with its rounding points moved, five at a time (refvar.sh). E: the engine's points (the residual after
# each add, each block's norm and post-norm once, every product's output, the convolution's gated value, the MLP's activated product, the final norm, the
# logits), beside the description's own in the attention. usage: variants.sh
set -uo pipefail
W=${W:?the work directory on the machine}; export W CPUS=5
A="--users 15 --tokens 16 --prompt-tokens 64"; S=GLYD_REF_SEQS=/w/out/text.txt
E=res,pre,post,prod,cy,m,final,head
{
  # the engine's points with one lifted to f32
  echo "t-eng-res|GLYD_REF_ROUND=pre,post,prod,cy,m,final,head"
  echo "t-eng-pre|GLYD_REF_ROUND=res,post,prod,cy,m,final,head"
  echo "t-eng-post|GLYD_REF_ROUND=res,pre,prod,cy,m,final,head"
  echo "t-eng-prod|GLYD_REF_ROUND=res,pre,post,cy,m,final,head"
  echo "t-eng-cym|GLYD_REF_ROUND=res,pre,post,prod,final,head"
  echo "t-eng-head|GLYD_REF_ROUND=res,pre,post,prod,cy,m"
  echo "t-eng-attn|GLYD_REF_ROUND=$E GLYD_REF_F32=attn"
  # one point alone, the rest f32
  echo "t-only-res|GLYD_REF_ROUND=res GLYD_REF_F32=all"
  echo "t-only-pre|GLYD_REF_ROUND=pre GLYD_REF_F32=all"
  echo "t-only-post|GLYD_REF_ROUND=post GLYD_REF_F32=all"
  echo "t-only-prod|GLYD_REF_ROUND=prod GLYD_REF_F32=all"
  echo "t-only-cu|GLYD_REF_ROUND=cu GLYD_REF_F32=all"
  # the engine's points in a third of the depth only (blocks, two a layer), the final norm and the logits f32
  echo "t-eng-b0-15|GLYD_REF_ROUND=res,pre,post,prod,cy,m GLYD_REF_ROUND_BLOCKS=0-15"
  echo "t-eng-b16-31|GLYD_REF_ROUND=res,pre,post,prod,cy,m GLYD_REF_ROUND_BLOCKS=16-31"
  echo "t-eng-b32-47|GLYD_REF_ROUND=res,pre,post,prod,cy,m GLYD_REF_ROUND_BLOCKS=32-47"
} | xargs -P 5 -I{} bash -c 'j="{}"; $W/scripts/refvar.sh "${j%%|*}" "'"$A"'" '$S' ${j#*|}'
echo "variants done $(date -u +%T)" >> $W/out/steps.log
