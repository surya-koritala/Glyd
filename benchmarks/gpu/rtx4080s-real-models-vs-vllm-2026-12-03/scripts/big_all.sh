#!/bin/bash
# Qwen/Qwen3-8B (16.4 GB of bf16, more than the card): vLLM with part of the weights left on the host (--cpu-offload-gb), Glyd at penguin and the lossy levels.
set -uo pipefail
W=${W:-$HOME/glyd-scratch/realcmp}
Q8=/cache/hf/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
$W/session.sh q8-vllm-bfloat16 vllm $Q8 --dtype bfloat16 --gpu-memory-utilization 0.92 --cpu-offload-gb 6 --max-model-len 4096 --max-logprobs 20
for lv in penguin kestrel linnet wren; do
  $W/session.sh q8-glyd-$lv glyd Qwen/Qwen3-8B:$lv --users 1 --ctx 4096 --no-draft
done
echo all-done > $W/out/big_all.done
