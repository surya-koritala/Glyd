#!/bin/bash
# The runs of this part, a release at a time, each server a start of its own, all steps of a key in one turn of the machine's GPU queue (gpu-run).
# Quantized releases (Glyd decodes each at load to bf16, penguin; the reference reads the same snapshot as stored):
#   dnv   nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4     ModelOpt NVFP4, W4A16
#   dmx   nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8     compressed-tensors MXFP8
#   gmx   quark75/granite-4.2-3b-MXFP4A16-GPTQ             compressed-tensors MXFP4, W4A16
#   dfp8  UntrainedExperts/granite-docling-v2-2b-FP8        compressed-tensors FP8 a channel, dynamic FP8 activations a token
#   di8   Beling86/granite-docling-v2-2b-W8A8-INT8          compressed-tensors INT8 a channel, dynamic INT8 activations a token
#   cnf4  ubr-physical-ai/Cosmos3-Edge-NF4-bnb              bitsandbytes NF4, double quantization
#   aion  PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16      compressed-tensors NVFP4, W4A16
# Their families' bf16 releases, fed the ids Glyd made of the quantized release (the same tokenizer):
#   dory  nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 (ids of dnv)    gran  ibm-granite/granite-4.2-3b (ids of gmx)
#   docl  ibm-granite/granite-docling-v2-2b (ids of dfp8)             c3    nvidia/Cosmos3-Edge (ids of cnf4)
#   aionb microsoft/Aion-1.0-Instruct-2.3B (ids of aion)
#   aionm, aionbm: Aion's NVFP4 and bf16 releases for the reference only, as Mellum checkpoints (aion_mellum.py; ids of aion), steps vllm-*
#   SGLang's image has no bitsandbytes: for cnf4 its container installs it from PyPI before the server starts (PIPX, session.sh).
# usage: run.sh KEY [STEP...]   steps: glyd vllm-bf16 vllm-f16 vllm-f32 sgl-bf16 sgl-f32 (default: glyd vllm-bf16 vllm-f32)
#   vllm-f16: the reference in float16 where it refuses float32 on a quantized release (its activations with three more bits than bf16's)
#   glyd on a quantized key makes the ids (TOK=1 IDS=@); on a bf16 key it is fed the quantized key's ids. vllm-bf16 and sgl-bf16 ask twice
#   on a quantized key (AGAIN=1), and first make their own ids of the prompts (vLLM's /tokenize).
set -uo pipefail
export W=${W:?the work directory}
KEY=$1; shift; STEPS=${*:-glyd vllm-bf16 vllm-f32}
V=(--max-model-len 8192 --max-logprobs 20 --enforce-eager --gpu-memory-utilization ${GMU:-0.85})
NOMM=(--limit-mm-per-prompt '{"image":0,"video":0}')
G=(--users 1 --ctx 8192 --no-draft --yes)
SG=(--context-length 8192 --disable-decode-cuda-graph --disable-prefill-cuda-graph --mem-fraction-static ${MFS:-0.8})
VX=(); BASE=0
case $KEY in
  dnv) M=nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4 ;;
  dmx) M=nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-MXFP8 ;;
  gmx) M=quark75/granite-4.2-3b-MXFP4A16-GPTQ ;;
  dfp8) M=UntrainedExperts/granite-docling-v2-2b-FP8; VX=("${NOMM[@]}") ;;
  di8) M=Beling86/granite-docling-v2-2b-W8A8-INT8; VX=("${NOMM[@]}") ;;
  cnf4) M=ubr-physical-ai/Cosmos3-Edge-NF4-bnb; VX=("${NOMM[@]}"); export PIPX='bitsandbytes>=0.46.1' ;;
  aion) M=PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16 ;;
  dory) M=nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16; BASE=dnv ;;
  gran) M=ibm-granite/granite-4.2-3b; BASE=gmx ;;
  docl) M=ibm-granite/granite-docling-v2-2b; BASE=dfp8; VX=("${NOMM[@]}") ;;
  c3) M=nvidia/Cosmos3-Edge; BASE=cnf4; VX=("${NOMM[@]}") ;;
  aionb) M=microsoft/Aion-1.0-Instruct-2.3B; BASE=aion ;;
  aionm|aionbm) # the reference only: Aion's release (aionm: the NVFP4 one; aionbm: the bf16 one) read by transformers' Mellum through vLLM
       [ $KEY = aionm ] && { M=PureTensorAI/Aion-1.0-Instruct-2.3B-NVFP4A16; BASE=0; } || { M=microsoft/Aion-1.0-Instruct-2.3B; BASE=aion; } ;;
  *) echo "no such key: $KEY"; exit 2 ;;
esac
VX+=(${VEXTRA:-}); SGX=(${SEXTRA:-})
REF=$(ls -d $W/hub/models--${M/\//--}/snapshots/* | head -n 1)
if [ $BASE = 0 ]; then IDSF=$W/out/$KEY-glyd.prompts-ids.jsonl; AG=1; else IDSF=$W/out/$BASE-glyd.prompts-ids.jsonl; AG=0; fi
SREF=$REF
# SGLang's Cosmos3-Edge reader takes weights only from the official release's folders (transformer/, vision_encoder/); the NF4 release keeps
# the same tensors, under the same names, in one file at its root. SGLang is given a directory of links: the release's files, and that one
# file linked again as transformer/model.safetensors. Nothing of the file is changed.
if [ $KEY = cnf4 ]; then
  SREF=$W/cnf4-folders
  [ -e $SREF/transformer/model.safetensors ] || { mkdir -p $SREF/transformer && for f in $REF/*; do ln -sfn "$(readlink -f $f)" $SREF/$(basename $f); done \
    && ln -sfn "$(readlink -f $REF/model.safetensors)" $SREF/transformer/model.safetensors; }
fi
case $KEY in aionm|aionbm)
  IDSF=$W/out/aion-glyd.prompts-ids.jsonl; S=$REF; REF=$W/$KEY-as-mellum
  [ -s $REF/config.json ] || docker run --rm -u $(id -u):$(id -g) -v $W:$W --entrypoint python3 vllm/vllm-openai:v0.35.0 -I $W/aion_mellum.py $S $REF ;;
esac
if [ -z "${INNER:-}" ]; then
  # one turn of the GPU queue a step (a server's start, its prompts, its stop: one to two minutes), so CI's GPU job is not kept waiting
  for s in $STEPS; do
    $HOME/bin/gpu-run quantized -- env W=$W INNER=1 CLEAN=${CLEAN:-0} GMU=${GMU:-0.85} MFS=${MFS:-0.8} VEXTRA="${VEXTRA:-}" SEXTRA="${SEXTRA:-}" bash $W/run.sh $KEY $s
  done
  exit 0
fi
for s in $STEPS; do
  case $s in
    glyd) if [ $BASE = 0 ]; then TOK=1 IDS=@ bash $W/session.sh $KEY-glyd glyd $M:penguin "${G[@]}"
          else TOK=1 IDS=$IDSF bash $W/session.sh $KEY-glyd glyd $M:penguin "${G[@]}"; fi ;;
    vllm-bf16) TOK=1 IDS=$IDSF AGAIN=$AG bash $W/session.sh $KEY-vllm-bf16 vllm $REF --dtype bfloat16 "${V[@]}" "${VX[@]}" ;;
    vllm-f16) IDS=$IDSF bash $W/session.sh $KEY-vllm-f16 vllm $REF --dtype float16 "${V[@]}" "${VX[@]}" ;;
    vllm-f32) IDS=$IDSF bash $W/session.sh $KEY-vllm-f32 vllm $REF --dtype float32 "${V[@]}" "${VX[@]}" ;;
    sgl-bf16) IDS=$IDSF AGAIN=$AG bash $W/session.sh $KEY-sgl-bf16 sglang $SREF --dtype bfloat16 "${SG[@]}" "${SGX[@]}" ;;
    sgl-f32) IDS=$IDSF bash $W/session.sh $KEY-sgl-f32 sglang $SREF --dtype float32 "${SG[@]}" "${SGX[@]}" ;;
  esac
  tail -n 4 $W/out/run-$KEY-${s}.log
  # CLEAN=1: what Glyd wrote for the release (its decoded copy, its pack) deleted once its step is over, to keep the machine's disk free
  [ $s = glyd ] && [ "${CLEAN:-0}" = 1 ] && bash $W/clean.sh $M
done
