#!/bin/bash
# Every row of 16 sequences whose rows share the passes, held to the CPU reference of the layer kinds on the same weights, under the GPU lock.
set -uo pipefail
W=${W:?the work directory on the machine}
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  docker run --rm --name underload-checks --gpus all --memory=40g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 -e PART=${PART:-first} -w /w/src nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    E=/w/bin/main; D=$(ls -d /w/hub/models--ibm-granite--granite-4.2-3b/snapshots/*)
    run() { echo "\$ $*" | sed "s|$D|DIR|g; s|/w/bin/main|glyd-engine|"; timeout 1500 env "$@" > /tmp/o.txt 2>&1; rc=$?; grep -v "^$\|CUDA\|NVIDIA\|license\|Container image\|=====" /tmp/o.txt | cut -c1-900 | tail -30; echo "exit $rc"; }
    A="--level penguin --users 16 --tokens 8 --prompt-tokens 100"
    case ${PART:-first} in
      first) run $E usercheck dense --dir $D --ref $A ;;
      # (the rows of the reference recorded once, then the engine held to them three ways: as it serves, with the round of two passes, with prompts one a pass;
      # then two sequences, and 16 with the prompt length the check has by default)
      more)
        run $E usercheck dense --dir $D --ref --record /w/out/ref16.rec $A
        run $E usercheck dense --dir $D --ref-from /w/out/ref16.rec $A
        run GLYD_ENGINE_ONE_STEP=0 $E usercheck dense --dir $D --ref-from /w/out/ref16.rec $A
        run GLYD_ENGINE_BATCH_PREFILL=0 $E usercheck dense --dir $D --ref-from /w/out/ref16.rec $A
        run $E usercheck dense --dir $D --ref --level penguin --users 2 --tokens 8 --prompt-tokens 100
        run GLYD_ENGINE_BATCH_PREFILL=0 $E usercheck dense --dir $D --ref --level penguin --users 2 --tokens 8 --prompt-tokens 100
        run $E usercheck dense --dir $D --ref --level penguin --users 16 --tokens 8 ;;
    esac
  ' > $W/out/refcheck-${PART:-first}.txt 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
echo "refcheck ${PART:-first} done $(date -u +%T)" >> $W/out/steps.log
