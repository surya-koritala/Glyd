#!/bin/bash
# What exact replies cost: the speed table's client (load.py: 1, 4 and 16 users) and its mixed client (mixed.py: 8 decoding, 8 arriving), each a new
# server that waits for a clean machine. Three servers: main's build (before), this build with no flag (the default, to be level with main's), and this
# build with --exact-replies. 16 users and the mixed round twice.
# usage: cost.sh MODEL:LEVEL TAGPREFIX
set -uo pipefail
cd ${W:?the work directory on the machine}
export W GPU_LOCK=${GPU_LOCK:?the lock file that the users of the GPU share} CLEAN=1
M=$1; P=$2
for rep in 1 2; do
for f in "main main" "default ${NEW:-exact2}" "exact ${NEW:-exact2} --exact-replies"; do
  set -- $f; tag=$1; bin=$2; shift 2
  for n in 16 4 1; do
    [ $rep = 2 ] && [ $n != 16 ] && continue
    BIN=$bin CLIENT=load.py scripts/session.sh ${P}sp$rep-$tag-u$n glyd $M $n bench prompts-granite.json --users $n --ctx 8192 --no-draft "$@"
  done
  BIN=$bin CLIENT=mixed.py scripts/session.sh ${P}sp$rep-$tag-mixed glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft "$@"
  echo "${P}sp$rep-$tag done $(date -u +%T)" >> out/steps.log
done
done
echo "cost $P done $(date -u +%T)" >> out/steps.log
