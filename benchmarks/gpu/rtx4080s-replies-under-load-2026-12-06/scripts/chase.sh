#!/bin/bash
# The one divergence at a clear gap (group 2's first prompt, step 45), chased: the same list on two new servers; beside other prompts' content; alone
# twice on one server (the second time from the kept sequence, no other request anywhere); and with the switches that hold the kernels.
set -uo pipefail
cd ${W:?the work directory on the machine}
export W GPU_LOCK=${GPU_LOCK:?the lock file that the users of the GPU share} BIN=main CLIENT=ask.py TRACE=1
M=ibm-granite/granite-4.2-3b:penguin
s() { ASKS=$2 ENGINE_ENV=${3:-} scripts/session.sh $1 glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft; echo "$1 done $(date -u +%T)" >> out/steps.log; }
s h1 list:2:5
s h1b list:2:5
OTHERS=3 s h2 list:2:5
OTHERS=1 s h2b list:2:5
s h3 alone:2:5,alone:2:5
s h4 list:2:5,alone:3:5 "GLYD_ENGINE_ONE_STEP=0 -e GLYD_ENGINE_KEEP=0"
s h4b alone:2:5,list:3:5 "GLYD_ENGINE_ONE_STEP=0 -e GLYD_ENGINE_KEEP=0"
s h5 list:2:5,alone:3:5 GLYD_ENGINE_BATCH_PREFILL=0
s h5b alone:2:5,list:3:5 GLYD_ENGINE_BATCH_PREFILL=0
# (group 2's first prompt at every place of the list: at place k, counted from 0, its first 15 - k decode steps ride in the later prompts' passes)
for k in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do PLACE=$k s p$k list:2:5; done
echo "chase done $(date -u +%T)" >> out/steps.log
