#!/bin/bash
# google/gemma-4-12B-it (23 GB of bf16; Glyd's penguin level does not fit the card either): vLLM with part of the weights left on the host, Glyd at the lossy levels.
set -uo pipefail
W=${W:-$HOME/glyd-scratch/realcmp}
G=/cache/hf/hub/models--google--gemma-4-12B-it/snapshots/43c9d014b231474fa7212dbb48a762566c2b255d
$W/session.sh g12-vllm-bfloat16 vllm $G --dtype bfloat16 --gpu-memory-utilization 0.92 --cpu-offload-gb 12 --max-model-len 4096 --max-logprobs 20
for lv in kestrel linnet wren; do
  $W/session.sh g12-glyd-$lv glyd google/gemma-4-12B-it:$lv --users 1 --ctx 4096 --no-draft
done
echo all-done > $W/out/gemma_all.done
