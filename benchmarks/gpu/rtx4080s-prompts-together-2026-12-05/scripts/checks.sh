#!/bin/bash
# The GPU job's checks of several sequences at once, of each layer kind and of the stored logits, with the changed binary, under the GPU lock.
set -uo pipefail
W=${W:?the work directory on the machine}
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  docker run --rm --name together-checks --gpus all --memory=40g -v $W:/w -e HOME=/w/home -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    E=/w/bin/new
    run() { echo "\$ $*"; env "$@" > /tmp/o.txt 2>&1; rc=$?; tail -2 /tmp/o.txt | cut -c1-600; echo "exit $rc"; }
    for c in gemma4 qwen35 qwen35-wide dense muse kimi glm glm-dsa glm-dsa-f8; do
      run $E usercheck $c --users 4 --level penguin
      run GLYD_ENGINE_ONE_STEP=0 $E usercheck $c --users 4 --level penguin
      run GLYD_ENGINE_BATCH_PREFILL=0 $E usercheck $c --users 4 --level penguin
      run $E roundcheck $c
    done
    run $E usercheck dense --users 8 --level penguin
    run $E kindcheck
    run $E logitscheck --fixtures glyd-engine/tests/logits
  ' > $W/out/checks.txt 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
echo "checks done" >> $W/out/steps.log
