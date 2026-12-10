#!/bin/bash
# The float32 reference where it does not fit the 16 GB card: on the L4 machine, the reference in bf16 and in float32 and Glyd (the engine built
# for this pass from main at 4d754dad), all given the token ids Glyd fed on the RTX 4080 SUPER (prompts-NAME-ids.jsonl, copied from there).
# usage: l4.sh NAME REPO KIND REF_MODEL "BF16_ARGS" "F32_ARGS"
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
N=$1; R=$2; K=$3; M=$4; read -ra B <<< "$5"; read -ra F <<< "$6"
export GLYD_BIN=/data/glyd-scratch/v842/bin/glyd-engine GLYD_MOUNT="-v /data/glyd-scratch/v842/bin:/data/glyd-scratch/v842/bin:ro"
q() { ~/bin/gpu-run refs -- bash $W/session.sh "$@"; }
[ -s out/$N-l4-ref.gen.jsonl ] || q $N-l4-ref $K $M "$N-l4-ref=$W/prompts-$N-ids.jsonl" "${B[@]}"
[ -s out/$N-l4-ref-f32.gen.jsonl ] || q $N-l4-ref-f32 $K $M "$N-l4-ref-f32=$W/prompts-$N-ids.jsonl" "${F[@]}"
[ -s out/$N-l4-glyd.gen.jsonl ] || q $N-l4-glyd glyd $R:penguin "$N-l4-glyd=$W/prompts-$N-ids.jsonl" --users 1 --ctx 4096 --no-draft
bash $W/summary_pairs.sh $W/out "$N-l4-ref-f32 $N-l4-ref" "$N-l4-ref $N-l4-glyd" "$N-l4-ref-f32 $N-l4-glyd" > $W/out/compare-$N-l4.txt 2>&1
echo done > $W/out/$N-l4.done
