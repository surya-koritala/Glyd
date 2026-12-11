#!/bin/bash
# Under the GPU lock: an idle container, then for each of the MODES (a list with commas) in turn a load from a cold and from a warm page cache, REPS times over.
# usage: lm_run.sh MODES REPS [docker args...]
# Each load's record goes to out/load-modes/NAME.jsonl (OUTFILE names another), a file a round, so that no record file nears the tree's 64 KB.
set -uo pipefail
W=$HOME/glyd-scratch/measure
MODE=$1; REPS=$2; shift 2
NAME=${NAME:-$MODE}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
mkdir -p $W/out/load-modes $W/home
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $NAME $(date -u +%FT%TZ)"
    echo "containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; uptime; free -m | sed -n 2p
    docker run -d --name measure-lm --gpus all --memory=24g --memory-swap=24g --network host "$@" -v glyd-ci-cache:/cache:ro -v $W:/w $IMG sleep 1200 > /dev/null
    docker exec measure-lm sh -c 'ulimit -l'
    for i in $(seq 1 $REPS); do
      for m in ${MODE//,/ }; do
        for state in cold warm; do
          timeout 600 python3 $W/loadmode.py measure-lm $W/out/${OUTFILE:-load-modes/$NAME.jsonl} $m $state $NAME-$m-$state-$i ${SERVE_ARGS:-}
        done
      done
    done
    echo "containers at the end: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    docker rm -f measure-lm > /dev/null
    nvidia-smi --query-gpu=memory.used --format=csv,noheader; free -m | sed -n 2p
    echo "== end $(date -u +%FT%TZ)"
  } > $W/out/run-lm-$NAME.log 2>&1
) 9> $HOME/glyd-scratch/gpu.lock
cat $W/out/run-lm-$NAME.log
