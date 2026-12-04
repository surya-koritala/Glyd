#!/bin/bash
# baidu/Unlimited-OCR-2 with text prompts: Glyd at penguin, kestrel, linnet and wren (the plan's own context, one user), then vLLM of the machine's environment.
# After the server is ready each Glyd session times the streamed completions (time.sh), then ask.sh takes the tokens and log-probabilities.
set -uo pipefail
W=${W:-$HOME/glyd-scratch/realcmp}
export PROMPTS=$W/prompts-doc.jsonl
SNAP=/cache/hf/hub/models--baidu--Unlimited-OCR-2/snapshots/cb16b920ec2249c4b280f3aa67942e00b5099122
for lv in penguin kestrel linnet wren; do
  AFTER_READY="{ nvidia-smi --query-gpu=memory.used --format=csv,noheader; bash $W/time.sh http://127.0.0.1:8391 baidu/Unlimited-OCR-2:$lv $PROMPTS 128 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader; } > $W/out/doc-time-$lv.txt 2>&1" \
    $W/session.sh doc-glyd-$lv glyd baidu/Unlimited-OCR-2:$lv --users 1 --no-draft
done
$W/session.sh doc-vllm-bfloat16 vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.8 --max-model-len 32768 --max-logprobs 20 --trust-remote-code
echo all-done > $W/out/doc_all.done
