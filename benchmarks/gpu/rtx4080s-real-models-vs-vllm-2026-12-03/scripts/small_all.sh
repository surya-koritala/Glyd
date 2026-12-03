#!/bin/bash
# The two small releases on both engines: vLLM in float32 and in bf16 (its default for these checkpoints), Glyd at penguin, kestrel, linnet and wren.
set -uo pipefail
W=${W:-$HOME/glyd-scratch/realcmp}
Q35=/cache/hf/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17
Q3=/cache/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
for pair in "q35 $Q35 Qwen/Qwen3.5-0.8B" "q3 $Q3 Qwen/Qwen3-0.6B"; do
  set -- $pair
  for dt in float32 bfloat16; do
    $W/session.sh $1-vllm-$dt vllm $2 --dtype $dt --gpu-memory-utilization 0.45 --max-model-len 8192 --max-logprobs 20
  done
  for lv in penguin kestrel linnet wren; do
    $W/session.sh $1-glyd-$lv glyd $3:$lv --users 1 --ctx 8192 --no-draft
  done
done
echo all-done > $W/out/small_all.done
