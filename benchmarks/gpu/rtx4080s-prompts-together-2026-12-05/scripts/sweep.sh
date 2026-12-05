#!/bin/bash
# The sweep that set the bound: one binary (the change, built as `sweep`), the most prompt tokens a pass of several prompts has in all given by
# GLYD_ENGINE_PROMPTS_TOGETHER (0: a prompt of more than 64 tokens alone, as before the change), at 4 and 16 users.
set -uo pipefail
W=${W:?the work directory on the machine}
export CLEAN=1 BIN=sweep
G=ibm-granite/granite-4.2-3b; SW=ibm-granite/granite-swash-3b-a600m
for t in 0 256 512 1024 100000; do
  export ENGINE_ENV=GLYD_ENGINE_PROMPTS_TOGETHER=$t
  for n in 4 16; do
    bash $W/scripts/session.sh sweep-granite-penguin-t$t-u$n glyd $G:penguin $n bench $W/prompts/granite.json --users $n --ctx 8192 --no-draft
    bash $W/scripts/session.sh sweep-swash-penguin-t$t-u$n glyd $SW:penguin $n bench $W/prompts/swash.json --users $n --ctx 8192 --no-draft
  done
  CLIENT=mixed.py bash $W/scripts/session.sh sweep-granite-penguin-t$t-mixed glyd $G:penguin 16 bench $W/prompts/granite.json --users 16 --ctx 8192 --no-draft
done
echo "sweep done $(date -u +%FT%TZ)" >> $W/out/steps.log
