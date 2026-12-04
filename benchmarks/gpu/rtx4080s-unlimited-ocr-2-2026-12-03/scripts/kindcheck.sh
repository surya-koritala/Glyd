#!/bin/bash
# The layer check on the release's own tensors, the GPU's kinds against the CPU reference: 800 real tokens (the first 804 ids the engine fed for the
# 2,250-token prompt: 800 the prompt, 4 the steps), then 800 rows made at random.
# usage: kindcheck.sh IDS.jsonl   (ask.sh's)
set -uo pipefail
W=${W:-$HOME/glyd-scratch/ocr2rec}
SNAP=/cache/hf/hub/models--baidu--Unlimited-OCR-2/snapshots/cb16b920ec2249c4b280f3aa67942e00b5099122
T=$(jq -r 'select(.id == "doc-2k") | .prompt_ids[0:804] | map(tostring) | join(",")' $1)
bash $W/dev.sh kindcheck-real800 kindcheck unlimited-ocr-2 --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --steps 4 --sequence --tokens $T
bash $W/dev.sh kindcheck-random800 kindcheck unlimited-ocr-2 --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --prompt 800 --steps 4
