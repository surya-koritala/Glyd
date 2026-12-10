#!/bin/bash
# The releases of this part one after another (run.sh KEY each: one turn of the GPU queue a release), after the process given (an earlier run.sh).
# usage: all.sh PID KEY...
set -uo pipefail
cd ${W:-/data/glyd-scratch/refcmp}
while kill -0 "$1" 2> /dev/null; do sleep 10; done; shift
for k in "$@"; do echo "== $k $(date -u +%FT%TZ)"; bash run.sh $k > out/run-$k.driver.log 2>&1; echo "== $k done $(date -u +%FT%TZ)"; done
