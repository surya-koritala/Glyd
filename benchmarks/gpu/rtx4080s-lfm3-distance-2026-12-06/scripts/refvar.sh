#!/bin/bash
# The CPU reference alone on a run's sequences, its rows written out (the measuring build's GLYD_REF_DUMP), no GPU: `usercheck --ref --record`.
# usage: refvar.sh NAME ARGS [ENV...]   (ENV: GLYD_REF_SEQS=/w/out/FILE, GLYD_REF_F32=all, GLYD_REF_ROUND=res,pre,..., GLYD_REF_ROUND_BLOCKS=LO-HI,
# GLYD_REF_TRACE=/w/out/NAME/trace)
set -uo pipefail
W=${W:?the work directory on the machine}; NAME=$1; ARGS=$2; shift 2
E=""; for v in "$@"; do E="$E -e $v"; done
mkdir -p $W/out/$NAME/trace
docker run --rm --name lfm3dist-ref-$NAME --memory=12g --cpus=${CPUS:-6} -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -e GLYD_REF_DUMP=/w/out/$NAME $E \
  -e ARGS="$ARGS" -e NAME=$NAME -e SHOWN="$*" -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
  D=$(ls -d /w/hub/models--LiquidAI--LFM3-1.7B/snapshots/*)
  echo "\$ $SHOWN glyd-engine usercheck --dir DIR --ref --record FILE --level penguin $ARGS" | sed "s|/w/out/||g"
  timeout 3000 /w/bin/main usercheck --dir $D --ref --record /w/out/$NAME.rec --level penguin $ARGS > /tmp/o.txt 2>&1; rc=$?
  grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | sed "s|$D|DIR|g; s|/w/out/||g" | cut -c1-600 | tail -12; echo "exit $rc"; chown -R 1000:1000 /w/out
' > $W/out/$NAME.txt 2>&1
rmdir $W/out/$NAME/trace 2>/dev/null
echo "$NAME done $(date -u +%T)" >> $W/out/steps.log
