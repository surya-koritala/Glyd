#!/bin/bash
# The runs of this part, a release at a time, each server a start of its own through the machine's GPU queue (gpu-run), so the card is let go between them.
#   c3     nvidia/Cosmos3-Edge: Glyd at penguin (the ids it makes of the eight prompts, then those ids), vLLM in bf16 (its own ids, then Glyd's twice)
#          and in float32 (Glyd's ids): the reference's own spread
#   c3fp8  nvidia/Cosmos3-Edge-FP8: the same, vLLM reading the release as stored (ModelOpt FP8, hf_quant_config.json)
#   alp    nvidia/Alpamayo2-Edge: Glyd on the release; vLLM's Cosmos3-Edge reader on the release's vision-language model as a Cosmos3-Edge checkpoint
#          (alpamayo_vlm.py: the release's tensors under that reader's names)
#   ocr    baidu/Unlimited-OCR-2
#   mel    JetBrains/Mellum2.1-12B-A2.5B-Instruct: vLLM in bf16 with part of the weights in the computer's memory (--cpu-offload-gb)
#   SGLang (its official image) where vLLM does not read the release's text prompts: steps sgl-bf16 and sgl-f32, Glyd's ids.
# usage: run.sh KEY [STEP...]   (steps: glyd vllm-bf16 vllm-f32 sgl-bf16 sgl-f32; the first three by default). The steps of one release run in one turn of the GPU queue
#        (gpu-run takes the card once for them, a few minutes; each step's server is started and stopped on its own).
set -uo pipefail
export W=${W:-/data/glyd-scratch/refcmp}
KEY=$1; shift; STEPS=${*:-glyd vllm-bf16 vllm-f32}
# (Mellum in float32 is 48 GB: no float32 run of it here)
[ $# = 0 ] && [ $KEY = mel ] && STEPS="glyd vllm-bf16"
V=(--max-model-len 8192 --max-logprobs 20 --enforce-eager --gpu-memory-utilization 0.85)
NOMM=(--limit-mm-per-prompt '{"image":0,"video":0}')
G=(--users 1 --ctx 8192 --no-draft --yes)
SG=(--context-length 8192 --disable-decode-cuda-graph --disable-prefill-cuda-graph --mem-fraction-static 0.8)
snap() { ls -d $W/hub/models--${1/\//--}/snapshots/* | head -n 1; }
case $KEY in
  c3) M=nvidia/Cosmos3-Edge; REF=$(snap $M); VX=("${NOMM[@]}") ;;
  c3fp8) M=nvidia/Cosmos3-Edge-FP8; REF=$(snap $M); VX=("${NOMM[@]}") ;;
  alp) M=nvidia/Alpamayo2-Edge; REF=$W/alpamayo-vlm; VX=("${NOMM[@]}")
       [ -s $REF/config.json ] || docker run --rm -v /data/glyd-scratch:/data/glyd-scratch --entrypoint python3 vllm/vllm-openai:v0.35.0 -I $W/alpamayo_vlm.py "$(snap $M)" $REF ;;
  ocr) M=baidu/Unlimited-OCR-2; REF=$(snap $M); VX=("${NOMM[@]}") ;;
  mel) M=JetBrains/Mellum2.1-12B-A2.5B-Instruct; REF=$(snap $M); VX=(--cpu-offload-gb ${OFFLOAD:-10}); SG+=(--cpu-offload-gb ${OFFLOAD:-10}) ;;
  *) echo "no such key: $KEY"; exit 2 ;;
esac
IDSF=$W/out/$KEY-glyd.prompts-ids.jsonl
if [ -z "${INNER:-}" ]; then
  exec $HOME/bin/gpu-run refcmp -- env W=$W INNER=1 OFFLOAD=${OFFLOAD:-10} bash $W/run.sh $KEY $STEPS
fi
for s in $STEPS; do
  case $s in
    glyd) TOK=1 IDS=@ bash $W/session.sh $KEY-glyd glyd $M:penguin "${G[@]}" ;;
    vllm-bf16) TOK=1 IDS=$IDSF AGAIN=1 bash $W/session.sh $KEY-vllm-bf16 vllm $REF --dtype bfloat16 "${V[@]}" "${VX[@]}" ;;
    vllm-f32) IDS=$IDSF bash $W/session.sh $KEY-vllm-f32 vllm $REF --dtype float32 "${V[@]}" "${VX[@]}" ;;
    sgl-bf16) IDS=$IDSF AGAIN=1 bash $W/session.sh $KEY-sgl-bf16 sglang $REF --dtype bfloat16 "${SG[@]}" ;;
    sgl-f32) IDS=$IDSF bash $W/session.sh $KEY-sgl-f32 sglang $REF --dtype float32 "${SG[@]}" ;;
  esac
  tail -n 4 $W/out/run-$KEY-${s}.log
done
