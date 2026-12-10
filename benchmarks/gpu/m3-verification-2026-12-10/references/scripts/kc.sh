#!/bin/bash
# The layer check on Nanbeige's own tensors along c-long's ids and Glyd's first 62 made tokens (1,871 tokens: the prompt of 1,867 as one pass, then
# 4 steps, the last of which gives place 62): the GPU's every layer against the CPU float32 reference of the kinds. In the queue.
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
SNAP=/w/$(ls -d hub/models--Nanbeige--Nanbeige4.2-3B/snapshots/*)
T=$(jq -r 'select(.id == "c-long@62") | .prompt | map(tostring) | join(",")' prompts-nanb-force.jsonl)
~/bin/gpu-run refs -- bash -c "
  echo \"\\\$ glyd-engine kindcheck nanbeige --dir $SNAP --scratch /w/kc --ctx 2048 --chunk 1872 --steps 4 --sequence --tokens (c-long@62, 1,871 ids)\"
  echo \"start \$(date -u +%FT%TZ); gpu: \$(nvidia-smi --query-gpu=memory.used --format=csv,noheader)\"; t0=\$(date +%s)
  timeout 3000 docker run --rm --name refs-kc --gpus all --memory=40g --memory-swap=40g -v glyd-ci-cache:/cache:ro -v $W:/w -e HOME=/w/home \
    -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/target/release/glyd-engine kindcheck nanbeige --dir $SNAP \
    --scratch /w/kc --ctx 2048 --chunk 1872 --steps 4 --sequence --tokens $T 2>&1 | grep -v 'NVIDIA\|license\|Copyright\|^CUDA\|^==\|^\$\|tr: '
  echo \"exit \${PIPESTATUS[0]}; seconds \$(( \$(date +%s) - t0 ))\"
" > $W/out/kindcheck-nanb-clong62.txt 2>&1
echo done >> $W/out/kindcheck-nanb-clong62.txt
