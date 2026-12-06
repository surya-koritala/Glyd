#!/bin/bash
# The record's reply sessions: each a new server of MODEL at LEVEL for 16 users with --exact-replies (session.sh), asked by exact_ask.py.
# usage: proof.sh MODEL:LEVEL TAGPREFIX PART...   (ref servers turns)
set -uo pipefail
cd ${W:?the work directory on the machine}
export W GPU_LOCK=${GPU_LOCK:?the lock file that the users of the GPU share} BIN=${BIN:-exact2} CLIENT=exact_ask.py TRACE=${TRACE:-}
M=$1; P=$2; shift 2
FLAGS=${FLAGS:---exact-replies}
# s TAG ASKS: one server
s() { ASKS=$2 REF=$W/out/ref-$P scripts/session.sh $P$1 glyd $M 16 bench prompts-granite.json --users 16 --ctx 8192 --no-draft --return-tokens-as-token-ids $FLAGS; echo "$P$1 done $(date -u +%T): $(grep -c 'group' out/run-$P$1.log) asks" >> out/steps.log; }
all() { local way=$1 turn=$2 out=""; for d in g s; do for g in 0 1 2 3; do out="$out,$way:$g:$d:$turn"; done; done; echo ${out#,}; }
for part in "$@"; do
  case $part in
    ref)
      # (the references: every request alone on a server just started, each group greedy and drawn; kept as out/ref-P/alone-G-D-1.json)
      s a1 $(all alone 1)
      mkdir -p out/ref-$P
      for f in out/${P}a1-*-alone-*-1.json; do cp $f out/ref-$P/$(basename $f | sed -E "s/^${P}a1-[0-9]+-//"); done
      # (and the next turns sent whole to a server that holds nothing of them: alone-G-D-2.json)
      s a2 $(all alone 2)
      for f in out/${P}a2-*-alone-*-2.json; do cp $f out/ref-$P/$(basename $f | sed -E "s/^${P}a2-[0-9]+-//"); done ;;
    servers)
      # (three new servers asked 16 at once; one asked spread; one asked with prompts arriving while others decode; a second server alone)
      for k in 1 2 3; do s t$k $(all together 1); done
      SPREAD_MS=20 s p1 $(all spread 1)
      SPREAD_MS=150 s p2 $(all spread 1)
      s m1 $(all mixed 1)
      s a3 $(all alone 1) ;;
    again)
      # (one server, a group at a time: at once, the same at once again, then alone: the second and third asks go on from what the first left; and alone first)
      s w1 together:0:g:1,together:0:g:1,alone:0:g:1,together:1:g:1,together:1:g:1,alone:1:g:1,together:2:g:1,together:2:g:1,alone:2:g:1,together:3:g:1,together:3:g:1,alone:3:g:1,together:0:s:1,together:0:s:1,alone:0:s:1,together:1:s:1,together:1:s:1,alone:1:s:1,together:2:s:1,together:2:s:1,alone:2:s:1,together:3:s:1,together:3:s:1,alone:3:s:1
      s w2 alone:0:g:1,alone:0:g:1,together:0:g:1,alone:1:g:1,alone:1:g:1,together:1:g:1,alone:2:g:1,alone:2:g:1,together:2:g:1,alone:3:g:1,alone:3:g:1,together:3:g:1,alone:0:s:1,alone:0:s:1,together:0:s:1,alone:1:s:1,alone:1:s:1,together:1:s:1,alone:2:s:1,alone:2:s:1,together:2:s:1,alone:3:s:1,alone:3:s:1,together:3:s:1 ;;
    lite)
      # (a second model or level: one server at once, one spread, one with prompts arriving while others decode, one asked three times, one of next turns)
      s t1 $(all together 1)
      SPREAD_MS=20 s p1 $(all spread 1)
      s m1 $(all mixed 1)
      s w1 $(for d in g s; do for g in 0 1 2 3; do printf "together:$g:$d:1,together:$g:$d:1,alone:$g:$d:1,"; done; done | sed 's/,$//')
      s n2 $(for d in g s; do for g in 0 1 2 3; do printf "together:$g:$d:1,together:$g:$d:2,"; done; done | sed 's/,$//') ;;
    turns)
      # (a conversation's next turn on the server that answered its first turn, a group at a time: alone then alone, at once then at once, alone then arriving while others decode)
      s n1 alone:0:g:1,alone:0:g:2,alone:1:g:1,alone:1:g:2,alone:2:g:1,alone:2:g:2,alone:3:g:1,alone:3:g:2,alone:0:s:1,alone:0:s:2,alone:1:s:1,alone:1:s:2,alone:2:s:1,alone:2:s:2,alone:3:s:1,alone:3:s:2
      s n2 together:0:g:1,together:0:g:2,together:1:g:1,together:1:g:2,together:2:g:1,together:2:g:2,together:3:g:1,together:3:g:2,together:0:s:1,together:0:s:2,together:1:s:1,together:1:s:2,together:2:s:1,together:2:s:2,together:3:s:1,together:3:s:2
      s n3 alone:0:g:1,mixed:0:g:2,alone:1:g:1,mixed:1:g:2,alone:2:g:1,mixed:2:g:2,alone:3:g:1,mixed:3:g:2,alone:0:s:1,mixed:0:s:2,alone:1:s:1,mixed:1:s:2,alone:2:s:1,mixed:2:s:2,alone:3:s:1,mixed:3:s:2 ;;
  esac
done
echo "proof $P $* done $(date -u +%T)" >> out/steps.log
