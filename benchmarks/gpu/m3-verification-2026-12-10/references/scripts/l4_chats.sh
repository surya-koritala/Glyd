#!/bin/bash
# Dory's float32 run on the L4, the four chats in a start of their own: vLLM 0.35.0's FlexAttention (the one of its attention backends that
# runs float32 with heads of 256 on sm_89) stopped its engine after the four completions (torch's recompile limit, 16, was passed), so the
# chats were asked of a second start with the same flags.
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
jq -c 'select(.id | startswith("chat"))' prompts-dory-ids.jsonl > prompts-dory-ids-chats.jsonl
SNAP=/w/$(ls -d hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/*)
VLLM_IMAGE=vllm/vllm-openai:v0.35.0 ~/bin/gpu-run refs -- bash $W/session.sh dory-l4-ref-f32b vllm $SNAP "dory-l4-ref-f32b=$W/prompts-dory-ids-chats.jsonl" \
  --dtype float32 --gpu-memory-utilization 0.95 --max-model-len 2048 --max-logprobs 20 --attention-backend FLEX_ATTENTION
