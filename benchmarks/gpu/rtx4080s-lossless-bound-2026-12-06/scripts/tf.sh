#!/bin/bash
# The release in the machine's installed transformers on a run's sequences (tf.py): in float32 on the CPU, then in bf16 on the GPU (the default
# attention, then the eager one) under the GPU lock. usage: tf.sh REPO DUMPDIR T
set -uo pipefail
W=${W:?the work directory on the machine}; REPO=$1; D=$W/out/$2; T=$3
SNAP=$(ls -d $W/hub/models--$(echo $REPO | sed "s|/|--|")/snapshots/*)
PY="${PYTHON:-python3} -I $W/scripts/tf.py"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$W/home/hf
{
  $PY $SNAP $D $T tf32 float32 cpu 2>&1 | tail -1
  (
    flock -w 3600 9 || { echo "no lock in 60 minutes"; exit 1; }
    for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
    $PY $SNAP $D $T tfbf bfloat16 cuda 2>&1 | tail -1
    $PY $SNAP $D $T tfbfe bfloat16 cuda eager 2>&1 | tail -1
    $PY $SNAP $D $T tf32g float32 cuda 2>&1 | tail -1
  ) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
} >> $W/out/tf-$2.txt 2>&1
echo "tf $2 done $(date -u +%T)" >> $W/out/steps.log
