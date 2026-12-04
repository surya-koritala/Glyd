#!/bin/bash
# The layer check on the release's own tensors, the GPU's kinds against the CPU reference: 800 real tokens (the first 804 ids the engine fed for the
# long completion prompt: 800 the prompt, 4 the steps) as one sequence, then 800 rows made at random.
# usage: kindcheck.sh IDS.jsonl   (ask.sh's)
set -uo pipefail
W=${W:?the work directory on the machine}
SNAP=$(cd $W && ls -d hub/models--ibm-granite--granite-4.2-3b/snapshots/*)
T=$(jq -r 'select(.id == "c-long") | .prompt_ids[0:804] | map(tostring) | join(",")' $1)
mkdir -p $W/kc
bash $W/dev.sh kindcheck-real800 kindcheck granite --dir /w/$SNAP --scratch /w/kc --ctx 1024 --chunk 800 --steps 4 --sequence --tokens $T
bash $W/dev.sh kindcheck-random800 kindcheck granite --dir /w/$SNAP --scratch /w/kc --ctx 1024 --chunk 800 --prompt 800 --steps 4
