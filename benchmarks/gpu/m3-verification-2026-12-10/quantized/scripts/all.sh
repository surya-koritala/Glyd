#!/bin/bash
# Runs one after another (run.sh each: one turn of the GPU queue a key), after the process given ends (an earlier run.sh or all.sh).
# usage: all.sh PID KEY[:STEP,STEP...]...      e.g. all.sh 1234 dmx gmx:glyd,vllm-bf16 cnf4:glyd,sgl-bf16,sgl-f32
set -uo pipefail
cd ${W:?the work directory}
while kill -0 "$1" 2> /dev/null; do sleep 10; done; shift
for k in "$@"; do
  key=${k%%:*}; steps=""; [ "$k" != "$key" ] && steps=${k#*:}
  echo "== $key ${steps//,/ } $(date -u +%FT%TZ)"
  bash run.sh $key ${steps//,/ } > out/run-$key.driver.log 2>&1
  echo "== $key done $(date -u +%FT%TZ)"
done
