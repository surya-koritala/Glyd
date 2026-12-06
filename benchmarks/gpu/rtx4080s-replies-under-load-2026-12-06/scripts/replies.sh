#!/bin/bash
# The record's reply sessions: each a new server of Granite 4.2 3B at penguin for 16 users (session.sh), asked by ask.py.
# usage: replies.sh PART...   (first cold dumps flags)
set -uo pipefail
cd ${W:?the work directory on the machine}
export W GPU_LOCK=${GPU_LOCK:?the lock file that the users of the GPU share} BIN=main CLIENT=ask.py TRACE=1
M=ibm-granite/granite-4.2-3b:penguin
# s TAG ASKS [ENV]: one server
s() { ASKS=$2 ENGINE_ENV=${3:-} scripts/session.sh $1 glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft; echo "$1 done $(date -u +%T)" >> out/steps.log; }
for part in "$@"; do
  case $part in
    first)
      # (one server asked many ways one after another: only its first ask finds nothing in the cache; the others go on from kept sequences)
      s a1 alone:0:5,alone:0:0,alone:0:5,together:0:5,together:0:5,together:0:5,together:0:5,together:0:0,together:0:0,list:0:5,list:0:5,list:0:5,list:0:0,list:0:0,alone:0:5
      s a2 together:0:5,together:0:5,list:0:5,list:0:5,alone:0:5,alone:1:5,together:1:5,together:1:5,alone:2:5,together:2:5,together:2:5,alone:3:5,together:3:5,together:3:5 ;;
    cold)
      s b1 alone:0:5
      for k in 1 2 3 4 5 6; do s c$k together:0:5; done
      for k in 1 2 3; do s l$k list:0:5; done
      s g1 alone:1:5,alone:2:5,alone:3:5
      s g2 together:1:5,together:2:5,together:3:5
      s g3 together:1:5,together:2:5,together:3:5
      s n1 alone:0:0
      s n2 together:0:0 ;;
    flags)
      # (each switch: a server asked alone first, then another group together, then both again warm; and a server asked the other way round)
      for f in "bp0 GLYD_ENGINE_BATCH_PREFILL=0" "os0 GLYD_ENGINE_ONE_STEP=0" "df GLYD_ENGINE_DECODE_FROM=1000000" "keep0 GLYD_ENGINE_KEEP=0" \
               "os0keep0 GLYD_ENGINE_ONE_STEP=0 -e GLYD_ENGINE_KEEP=0" "dfkeep0 GLYD_ENGINE_DECODE_FROM=1000000 -e GLYD_ENGINE_KEEP=0"; do
        set -- $f; tag=$1; shift
        s $tag-a alone:0:5,together:1:5,alone:0:5,together:1:5 "$*"
        s $tag-b together:0:5,alone:1:5,together:0:5 "$*"
      done ;;
    dumps)
      COUNT=1 NEW=3 s d1 alone:0:5,alone:0:5 GLYD_OP_DUMP=/w/out/opdump-d1
      COUNT=2 NEW=3 SPREAD_MS=5 s d2 spread:0:5 GLYD_OP_DUMP=/w/out/opdump-d2
      COUNT=16 NEW=3 s d3 list:0:5 GLYD_OP_DUMP=/w/out/opdump-d3 ;;
  esac
done
echo "replies done $(date -u +%T)" >> out/steps.log
