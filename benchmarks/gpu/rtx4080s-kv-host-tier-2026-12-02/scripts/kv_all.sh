#!/bin/bash
# The whole measurement: STARTS servers for each prefix length and each setting of the host tier (on: 8 GiB, the default; off: 0), one after another, the GPU lock
# taken for each start and given back after it. usage: kv_all.sh [STARTS]
set -uo pipefail
W=$HOME/glyd-scratch/measure
N=${1:-5}
seed=10000
for i in $(seq 1 $N); do
  for len in 1024 4096; do
    for mode in on off; do
      gib=8; [ $mode = off ] && gib=0
      seed=$((seed + 1000))
      $W/kv_run.sh $mode-$len-$i $gib --length $len --repeats 3 --others 4 --other-tokens 4400 --seed $seed
      tail -n +1 $W/out/run-$mode-$len-$i.log | grep -E "^(length|containers|client|the server|no lock)" 
    done
  done
done
echo ALL-DONE
