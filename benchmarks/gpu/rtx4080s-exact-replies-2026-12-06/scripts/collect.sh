#!/bin/bash
# The record's files from the sessions' output (out/ of the work directory): run after every session.
set -uo pipefail
cd ${W:?the work directory on the machine}; O=out; R=record; rm -rf $R; mkdir -p $R
C=scripts/exact_cmp.py
{
  echo "# Granite 4.2 3B at penguin, --exact-replies: every ask of every new server against the same request alone on a new server (a1; the next turns: a2)."
  echo "# t1 to t3: 16 at once. p1, p2: a request every 20 and 150 ms. m1: 8 arrive once the other 8 have their first token. a3: alone, a second server."
  echo "# w1, w2, w3: a group asked three times on one server (at once, at once, alone; alone, alone, at once). n1 to n5: a first turn, then its next turn on the same server."
  python3 $C $O/ref-pg- $O/pg-t?-*.json $O/pg-p?-*.json $O/pg-m1-*.json $O/pg-a3-*.json $O/pg-w?-*.json $O/pg-n?-*.json
  if ls $O/kg-t1-*.json > /dev/null 2>&1; then
    echo "# the same release at kestrel (a lossy level, packed on the machine): against its own references (kg-a1, kg-a2)"
    python3 $C $O/ref-kg- $O/kg-t1-*.json $O/kg-p1-*.json $O/kg-m1-*.json $O/kg-w1-*.json $O/kg-n2-*.json
  fi
} > $R/replies.tsv
{
  echo "# the prompt tokens each ask found in the server's cache (servers that tell it: GLYD_ENGINE_CACHED_USAGE=1), and the ask's seconds"
  grep -h "found in the cache" $O/run-pg-w3.log $O/run-pg-n4.log $O/run-pg-n5.log 2> /dev/null
  echo "# the same asks' seconds on servers that do not tell (w1: at once, at once again, alone)"
  grep -h "found in the cache" $O/run-pg-w1.log | sed 's/, 0 of .*//' | head -12
} > $R/cache.txt
for c in c5 c6 c7 c8; do [ -f $O/chk-$c.txt ] && { echo "## $c"; grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====\|ngc\|/tmp/glyd-" $O/chk-$c.txt | cut -c1-400; }; done > $R/checks.txt
rm -rf sp && mkdir -p sp && cp $O/pg-sp*.tsv $O/run-pg-sp*.log sp/ && python3 scripts/summarize.py sp | grep -v mixed > $R/speed.tsv
for f in $O/pg-sp*-mixed.mixed.tsv; do echo "# $(basename $f .mixed.tsv)"; cat $f; done > $R/mixed.tsv
{
  for f in $O/run-*.log; do grep -h "^== \|before the start\|seconds from the start\|before the requests\|after the requests\|client rc\|the server did not" $f | cut -c1-260; done
  echo "# runs that ended while a CI GPU job was in progress on the machine"; cat $O/ci-overlap.log 2> /dev/null
} > $R/runs.txt
{
  for t in sw-refused sw-default; do [ -f $O/serve-$t.log ] && { echo "## $t"; grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====\|ngc\|Packing\|Downloading" $O/serve-$t.log | cut -c1-700; grep -h "group\|did not come up" $O/run-$t.log; }; done
} > $R/refusal.txt
cp $O/pull.log $R/pull.txt
wc -c $R/*
