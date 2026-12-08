#!/bin/bash
# This branch's GPU checks in the CI image, the GPU lock held for the whole run. CMDS: the commands to run (a file), each with $E the engine, $G glyd.
set -uo pipefail
W=${W:?the work directory on the machine}
L=${LOCK:?the machine's GPU lock file}
exec 9> $L
flock 9
echo "lock taken $(date)" > $W/${LOG:-gpu.log}
nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader >> $W/${LOG:-gpu.log}
docker run --rm --name q4-gpu --gpus all --memory=${MEM:-24g} --memory-swap=${MEM:-24g} --network host -v $W:/w ${EXTRA_MOUNT:-} -e CMDS="${CMDS:-/w/cmds.sh}" -e HF_HUB_OFFLINE=1 -e SARGS -e TAG -e LEVELS \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    apt-get update -qq > /dev/null 2>&1 && apt-get install -y -qq --no-install-recommends curl python3 ca-certificates > /dev/null 2>&1
    export E=/w/target/release/glyd-engine G=/w/target/release/glyd
    T=/w/tmp; rm -rf $T; mkdir -p $T; export TMPDIR=$T
    cd /w/src
    bash $CMDS
    rm -rf $T
  ' >> $W/${LOG:-gpu.log} 2>&1
echo "done $(date)" >> $W/${LOG:-gpu.log}
