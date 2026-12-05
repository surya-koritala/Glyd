#!/bin/bash
# The record's sessions: each configuration before (the binary `base`: main) and after (`new`: main with the change), one after the other, each
# session a new server that waits for a clean machine: 1, 4 and 16 users with load.py, 8 users decoding while 8 prompts arrive with mixed.py,
# and the replies themselves with replies.py (alone, and 16 together twice).
set -uo pipefail
W=${W:?the work directory on the machine}
export CLEAN=1
S="bash $W/scripts/session.sh"
G=ibm-granite/granite-4.2-3b; SW=ibm-granite/granite-swash-3b-a600m
for cfg in "granite-penguin $G:penguin granite" "granite-kestrel $G:kestrel granite" "swash-penguin $SW:penguin swash"; do
  set -- $cfg
  for n in 1 4 16; do
    for b in base new; do BIN=$b $S $1-$b-u$n glyd $2 $n bench $W/prompts/$3.json --users $n --ctx 8192 --no-draft; done
  done
  for b in base new; do BIN=$b CLIENT=mixed.py $S $1-$b-mixed glyd $2 16 bench $W/prompts/$3.json --users 16 --ctx 8192 --no-draft; done
  for b in base new; do
    BIN=$b CLIENT=replies.py $S $1-$b-replies-alone glyd $2 1 bench $W/prompts/$3.json --users 16 --ctx 8192 --no-draft
    for k in 1 2; do BIN=$b CLIENT=replies.py $S $1-$b-replies-together$k glyd $2 16 bench $W/prompts/$3.json --users 16 --ctx 8192 --no-draft; done
  done
  echo "$1 done $(date -u +%FT%TZ)" >> $W/out/steps.log
done
echo "final done $(date -u +%FT%TZ)" >> $W/out/steps.log
