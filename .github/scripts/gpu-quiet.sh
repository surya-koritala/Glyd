#!/usr/bin/env bash
# Waits until no other program holds the GPU's memory (a measurement by hand on a shared runner), up to 30 minutes, then goes on and says so.
#   gpu-quiet.sh RUNNER_NAME
# On a runner that is this repository's alone (AWS's, a machine a job) one look is enough. On a shared one the card has to stay free for three looks ten
# seconds apart: a program that loads one model after another leaves it empty for a few seconds in between, and a check that began there ran beside the next.
set -euo pipefail
name=${1:-}; looks=3; case "$name" in glyd-aws-*) looks=1;; esac
used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
free=0; n=0; told=
while [ "$n" -lt 180 ]; do
  mib=$(used)
  if [ "$mib" -lt 2000 ]; then
    free=$((free + 1)); [ "$free" -ge "$looks" ] && break
  else
    free=0; [ -n "$told" ] || echo "the GPU has $mib MiB in use: waiting for it"; told=1
  fi
  sleep 10; n=$((n + 1))
done
echo "the GPU has $(used) MiB in use after $((n * 10)) s of waiting"
