#!/bin/bash
# One server under the machine's GPU lock, the machine sampled meanwhile (watch.sh), the prompts asked of it, the server stopped. In order: the seconds to
# ready, /stats, the timed pass (time.sh: each prompt streamed twice, the first of the two with the expert cache as the load left it), /stats, ask.sh
# twice (runs a and b: the tokens and log-probabilities), /stats, chat.sh, /stats.
# usage: session.sh TAG MODEL[:LEVEL] [serve args...]     env MEM (the container's memory limit, default 50g), READY (seconds to wait, default 3600)
set -uo pipefail
W=${W:?the work directory of this record on the machine}
TAG=$1; MODEL=$2; shift 2
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
PORT=8397; U=http://127.0.0.1:$PORT
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $TAG $MODEL $* $(date -u +%FT%TZ)"
    echo "containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    echo "gpu at the start: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader); $(uptime); $(grep MemAvailable /proc/meminfo | tr -s ' ')"
    t0=$EPOCHREALTIME
    docker run -d --name bolt-serve --gpus all --memory=${MEM:-50g} --memory-swap=${MEM:-50g} --network host -v $W:/w -v $W/hub:/hub:ro -v $W/hub2:/hub2:ro \
      -e HOME=/w/home -e HF_HUB_CACHE=${CACHE:-/hub} -e HF_HUB_OFFLINE=1 $IMG /w/target/release/glyd-engine serve "$MODEL" --port $PORT "$@" > /dev/null
    bash $W/s/watch.sh bolt-serve $W/out/$TAG.mem.tsv &
    ready=0
    for _ in $(seq 1 $(( ${READY:-3600} / 2 ))); do
      curl -sf --max-time 2 $U/v1/models > /dev/null 2>&1 && { ready=1; break; }
      [ "$(docker inspect -f '{{.State.Running}}' bolt-serve 2> /dev/null)" = true ] || break
      sleep 2
    done
    echo "seconds to ready: $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.1f", b - a }') (ready=$ready)"
    if [ $ready = 1 ]; then
      echo "gpu with the model loaded: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); $(grep MemAvailable /proc/meminfo | tr -s ' ')"
      name=$(curl -s $U/v1/models | jq -r '.data[0].id')
      echo "served as: $name"
      curl -s $U/stats > $W/out/$TAG.stats0.json
      timeout 3000 bash $W/s/time.sh $U "$name" $W/prompts.jsonl 64 2 > $W/out/$TAG.time.tsv
      echo "time rc=$?"
      curl -s $U/stats > $W/out/$TAG.stats1.json
      for r in a b; do
        timeout 3000 bash $W/s/ask.sh $U "$name" $W/prompts.jsonl $W/out/$TAG-$r 5 64 '{}'
        echo "ask $r rc=$?"
      done
      curl -s $U/stats > $W/out/$TAG.stats2.json
      timeout 3000 bash $W/s/chat.sh $U "$name" 1024 > $W/out/$TAG.chat.jsonl
      echo "chat rc=$?"
      curl -s $U/stats > $W/out/$TAG.stats3.json
      echo "gpu after the prompts: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); $(grep MemAvailable /proc/meminfo | tr -s ' ')"
    else
      echo "the server did not come up"
    fi
    echo "containers at the end: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    docker logs bolt-serve 2>&1 | tr '\r' '\n' > $W/out/serve-$TAG.log
    echo "server: running $(docker inspect -f '{{.State.Running}} exit {{.State.ExitCode}} oom-killed {{.State.OOMKilled}}' bolt-serve)"
    docker stop -t 20 bolt-serve > /dev/null; docker rm bolt-serve > /dev/null
    wait
    echo "gpu at the end: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    echo "== end $(date -u +%FT%TZ)"
  } > $W/out/run-$TAG.log 2>&1
) 9> ${LOCK:?the lock file the users of this GPU share}
echo done >> $W/out/run-$TAG.log
