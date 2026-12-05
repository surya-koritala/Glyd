#!/bin/bash
# The layer check on MiniCPM-V-4.7-1B's own tensors (its text model: the Qwen3.5 layout, Gated DeltaNet) along 800 real tokens and 4 steps, the
# reference's Gated DeltaNet rounding at the points given (GLYD_LIN_POINTS of the diagnostic build, scripts/diag.patch: 1 the products, 2 the
# convolution's output, 4 beta, 8 the rule's output, 16 the gated norm's; 32 the state, 64 the normed q and k). No points: the build's own.
# usage: [ROWS=1] kcdn.sh TAG [POINTS...]
set -uo pipefail
W=${W:?the work directory on the machine}
TAG=$1; shift
SNAP=/w/$(cd $W && ls -d hub/models--openbmb--MiniCPM-V-4.7-1B/snapshots/*)
T=$(jq -r 'select(.id == "c-long") | .prompt_ids[0:804] | map(tostring) | join(",")' $W/out/mcpm-penguin.ids.jsonl)
mkdir -p $W/kc
A=(kindcheck minicpm --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --steps 4 --sequence --tokens $T)
if [ $# = 0 ]; then
  DEVENV="${ROWS:+-e GLYD_KINDCHECK_ROWS=1}" bash $W/dev.sh $TAG "${A[@]}"
else
  for b in "$@"; do DEVENV="-e GLYD_LIN_POINTS=$b ${ROWS:+-e GLYD_KINDCHECK_ROWS=1}" bash $W/dev.sh $TAG-points$b "${A[@]}"; done
fi
