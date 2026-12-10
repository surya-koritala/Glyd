#!/bin/bash
# One release against its reference: Glyd at penguin on the eight prompts (the token ids it feeds), then, all given those ids: the reference in
# bf16, Glyd again, the reference from a second start, the reference in float32 (if F32_ARGS is given). Each session in the machine's GPU queue.
# usage: pair.sh NAME REPO KIND REF_MODEL "BF16_ARGS" ["F32_ARGS"]      (KIND and REF_MODEL as session.sh takes them)
# env: REF_MODEL_F32, the float32 run's model where it is another file (llama.cpp's GGUF)
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
N=$1; R=$2; K=$3; M=$4; MF=${REF_MODEL_F32:-$4}; read -ra B <<< "$5"; read -ra F <<< "${6:-}"
GLYD=(--users 1 --ctx 4096 --no-draft)
q() { ~/bin/gpu-run refs -- bash $W/session.sh "$@"; }
[ -s out/$N-glyd-text.gen.jsonl ] || q $N-glyd-text glyd $R:penguin "$N-glyd-text=$W/prompts.jsonl" "${GLYD[@]}"
jq -c '{id, kind:"completion", prompt:.prompt_ids}' out/$N-glyd-text.ids.jsonl > prompts-$N-ids.jsonl
[ "$(wc -l < prompts-$N-ids.jsonl)" = 8 ] || { echo "Glyd's ids are missing"; exit 1; }
[ -s out/$N-ref.gen.jsonl ] || q $N-ref $K $M "$N-ref=$W/prompts-$N-ids.jsonl" "${B[@]}"
[ -s out/$N-glyd-ids.gen.jsonl ] || q $N-glyd-ids glyd $R:penguin "$N-glyd-ids=$W/prompts-$N-ids.jsonl" "${GLYD[@]}"
[ -s out/$N-ref-again.gen.jsonl ] || q $N-ref-again $K $M "$N-ref-again=$W/prompts-$N-ids.jsonl" "${B[@]}"
[ ${#F[@]} -gt 0 ] && { [ -s out/$N-ref-f32.gen.jsonl ] || q $N-ref-f32 $K $MF "$N-ref-f32=$W/prompts-$N-ids.jsonl" "${F[@]}"; }
bash $W/summary_pairs.sh $W/out "$N-ref $N-ref-again" "$N-ref-f32 $N-ref" "$N-ref $N-glyd-ids" "$N-ref-f32 $N-glyd-ids" "$N-glyd-text $N-glyd-ids" > $W/out/compare-$N.txt 2>&1
echo done > $W/out/$N.done
