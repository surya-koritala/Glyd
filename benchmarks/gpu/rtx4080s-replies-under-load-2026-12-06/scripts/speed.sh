#!/bin/bash
# What the switches cost: the speed client of the speed table (load.py: 1, 4 and 16 users) and its mixed client (8 decoding, 8 arriving), each a new
# server that waits for a clean machine; and a prompt pass's time by its rows.
set -uo pipefail
cd ${W:?the work directory on the machine}
export W GPU_LOCK=${GPU_LOCK:?the lock file that the users of the GPU share} BIN=main CLEAN=1
M=ibm-granite/granite-4.2-3b:penguin
CLEAN=0 TRACE=1 CLIENT=lens.py scripts/session.sh lens glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft
for rep in 1 2; do
for f in "default" "os0keep0 GLYD_ENGINE_ONE_STEP=0 -e GLYD_ENGINE_KEEP=0" "bp0 GLYD_ENGINE_BATCH_PREFILL=0"; do
  set -- $f; tag=$1; shift
  for n in 16 4 1; do
    [ $rep = 2 ] && [ $n != 16 ] && continue
    ENGINE_ENV="$*" CLIENT=load.py scripts/session.sh sp$rep-$tag-u$n glyd $M $n bench prompts-granite.json --users $n --ctx 8192 --no-draft
  done
  ENGINE_ENV="$*" CLIENT=mixed.py scripts/session.sh sp$rep-$tag-mixed glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft
  echo "sp$rep-$tag done $(date -u +%T)" >> out/steps.log
done
done
echo "speed done $(date -u +%T)" >> out/steps.log
