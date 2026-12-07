#!/bin/bash
# One GPU job's steps, in the job's image and container options (the CI cache read only), under the machine's GPU lock.
# usage: job.sh TAG DIR   (DIR = extract.py's output under $W/steps)   Writes $W/out/job-TAG.log
set -uo pipefail
W=${W:?the work directory on the machine}
TAG=$1; DIR=$2
mkdir -p $W/out $W/home $W/hf $W/glyd
{
  echo "== $TAG $(date -u +%FT%TZ)"
  exec 9> ${GPU_LOCK:?the lock file of the machine's GPU}
  flock -w 3600 9 || { echo "no lock in an hour"; exit 1; }
  for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
  echo "gpu before: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) load $(cut -d' ' -f1-3 /proc/loadavg); processes [$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | sed 's|.*/||' | tr '\n' ';')]"
  docker run --rm --name cimodels-job --gpus all --memory=28g --memory-swap=28g -v glyd-ci-cache:/cache:ro -v $W:/w -v $W/clients-venv:/tmp/clients \
    --env-file $DIR/job.env -e HOME=/w/home -e HF_HOME=/w/hf -e GLYD_CACHE=/w/glyd -e CARGO_HOME=/w/cargo -e RUSTUP_HOME=/w/rustup -e CARGO_TARGET_DIR=/w/target \
    -e E=/w/target/release/glyd-engine -e GITHUB_ENV=/w/home/github_env -e RUNNER_TEMP=/w/home/runner_temp -e GITHUB_WORKSPACE=/w/src \
    -e GITHUB_REPOSITORY=surya-koritala/Glyd -e GITHUB_SHA=$(cat $W/src.sha) -e GITHUB_EVENT_NAME=pull_request ${EXTRA:-} \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c ": > /w/home/github_env; mkdir -p /w/home/runner_temp; apt-get update -qq > /dev/null; apt-get install -y -qq --no-install-recommends build-essential pkg-config curl git ca-certificates python3 python3-venv jq > /dev/null; bash /w/scripts/runsteps.sh /w/steps/$(basename $DIR); rc=\$?; chown -R 1000:1000 /w/src /w/home /w/out /w/glyd /w/hf /w/steps /w/target/release 2>/dev/null; exit \$rc"
  echo "job rc=$?"
  echo "gpu after: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  echo "== end $(date -u +%FT%TZ)"
} > $W/out/job-$TAG.log 2>&1
