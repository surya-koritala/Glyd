#!/bin/bash
# The engine's own checks of rows beside others, on the release itself and on the random model the GPU job uses, under the GPU lock.
set -uo pipefail
cd ${W:?the work directory on the machine}
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  docker run --rm --name underload-checks --gpus all --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    E=/w/bin/main; D=$(ls -d /w/hub/models--ibm-granite--granite-4.2-3b/snapshots/*)
    run() { echo "\$ $*" | sed "s|$D|DIR|g; s|/w/bin/main|glyd-engine|"; env "$@" > /tmp/o.txt 2>&1; rc=$?; grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | cut -c1-900 | tail -${N:-60}; echo "exit $rc"; }
    run $E roundcheck dense --dir $D --level penguin --users 64
    run GLYD_ENGINE_BATCH_PREFILL=0 $E roundcheck dense --dir $D --level penguin --users 64
    run GLYD_ENGINE_DECODE_FROM=1000000 $E roundcheck dense --dir $D --level penguin --users 64
    run $E usercheck dense --dir $D --level penguin --users 16 --tokens 64 --prompt-tokens 100 --ctx 2048
    run $E usercheck dense --dir $D --level penguin --users 16 --tokens 64 --prompt-tokens 100 --ctx 2048
    run GLYD_ENGINE_BATCH_PREFILL=0 $E usercheck dense --dir $D --level penguin --users 16 --tokens 64 --prompt-tokens 100 --ctx 2048
    run $E usercheck dense --users 4 --level penguin
    run GLYD_ENGINE_BATCH_PREFILL=0 $E usercheck dense --users 4 --level penguin
    run $E roundcheck dense
  ' > $W/out/checks.txt 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
echo "checks done $(date -u +%T)" >> $W/out/steps.log
