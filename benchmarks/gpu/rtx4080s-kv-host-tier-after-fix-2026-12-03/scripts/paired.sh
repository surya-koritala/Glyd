#!/bin/bash
# The tier off on the very prompts the 20 starts gave the tier on (kv_all.sh's seeds of its `on` starts), for a comparison prompt by prompt. usage: paired.sh [STARTS]
set -uo pipefail
W=$HOME/glyd-scratch/kvcost
N=${1:-5}
for i in $(seq 1 $N); do
  for len in 1024 4096; do
    seed=$((10000 + (i - 1) * 4000 + 1000)); [ $len = 4096 ] && seed=$((seed + 2000))
    OUTFILE=off-same-seeds.jsonl $W/kv_run.sh offsame-$len-$i 0 --length $len --repeats 3 --others 4 --other-tokens 4400 --seed $seed
    grep -E "^(client|the server|no lock)" $W/out/run-offsame-$len-$i.log
  done
done
echo PAIRED-DONE
