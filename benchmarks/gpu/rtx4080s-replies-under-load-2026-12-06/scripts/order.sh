#!/bin/bash
# The arrival order held: servers asked together (each request's id kept), then new servers asked the same prompts as one list in the order of those ids.
set -uo pipefail
cd ${W:?the work directory on the machine}
export W GPU_LOCK=${GPU_LOCK:?the lock file that the users of the GPU share} BIN=main CLIENT=ask.py TRACE=1
M=ibm-granite/granite-4.2-3b:penguin
s() { ASKS=$2 ENGINE_ENV=${3:-} scripts/session.sh $1 glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft; echo "$1 done $(date -u +%T)" >> out/steps.log; }
for k in 7 8 9 10; do
  s c$k together:0:5
  ORDER=$W/out/c$k-together-0-5-0.json s r$k list:0:5
done
# (two prompts one after another, each cold, every operation's rows hashed: the second prompt's rows against the same prompt's beside a row that decodes, replies.sh's d2)
COUNT=2 NEW=3 s d4 alone:0:5 GLYD_OP_DUMP=/w/out/opdump-d4
# (the fourth server asked together, again as a list in its ids' order with the first two the other way round)
ASKS=list:0:5 ORDER=$W/out/c10-together-0-5-0.json SWAP=0,1 scripts/session.sh r10s glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft
echo "order done $(date -u +%T)" >> out/steps.log
