#!/bin/bash
# One command of the engine on the GPU, under the machine's GPU lock, in the GPU job's image, the machine sampled meanwhile (watch.sh); its output and
# its seconds to out/TAG.txt, the samples to out/TAG.mem.tsv.
# usage: run.sh TAG COMMAND [args...]     env MEM (the container's memory limit, default 50g), LIMIT (seconds, default 7200)
set -uo pipefail
W=${W:?the work directory of this record on the machine}
TAG=$1; shift
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "\$ glyd-engine $*"
    echo "start $(date -u +%FT%TZ); containers: $(docker ps --format '{{.Names}}' | tr '\n' ' '); gpu: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); $(grep MemAvailable /proc/meminfo | tr -s ' '); disk: $(df -BG --output=avail / | tail -1)"
    t0=$EPOCHREALTIME
    docker run -d --name bolt-run --gpus all --memory=${MEM:-50g} --memory-swap=${MEM:-50g} -v $W:/w -v $W/hub:/hub:ro -v $W/hub2:/hub2:ro -e HOME=/w/home -e HF_HUB_CACHE=${CACHE:-/hub} -e HF_HUB_OFFLINE=1 \
      nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/target/release/glyd-engine "$@" > /dev/null
    bash $W/s/watch.sh bolt-run $W/out/$TAG.mem.tsv &
    rc=$(timeout ${LIMIT:-7200} docker wait bolt-run) || { echo "over the limit of ${LIMIT:-7200} s: stopped"; docker stop -t 5 bolt-run > /dev/null; rc=timeout; }
    wait
    docker logs bolt-run 2>&1 | tr '\r' '\n' | sed -n '/^==========$/,/^$/!p' | grep -v 'NVIDIA Deep Learning Container License\|By pulling and using\|developer.nvidia.com/ngc\|A copy of this license\|Container image Copyright\|^CUDA Version\|^$' | tail -n ${TAIL:-200}
    echo "exit $rc; oom-killed $(docker inspect -f '{{.State.OOMKilled}}' bolt-run); seconds $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.1f", b - a }')"
    docker rm bolt-run > /dev/null
    echo "end $(date -u +%FT%TZ); containers: $(docker ps --format '{{.Names}}' | tr '\n' ' '); disk: $(df -BG --output=avail / | tail -1); packs: $(du -sBG $W/home/.cache/glyd/engine/* 2> /dev/null | tr '\t\n' '  ')"
  } > $W/out/$TAG.txt 2>&1
) 9> ${LOCK:?the lock file the users of this GPU share}
echo done >> $W/out/$TAG.txt
