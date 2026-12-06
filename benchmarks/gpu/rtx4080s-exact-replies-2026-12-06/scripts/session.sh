#!/bin/bash
# One server under the machine's GPU lock: started, timed to its first token, measured (load.py) or not, stopped.
# usage: session.sh TAG glyd  MODEL[:LEVEL] USERS MODE PROMPTS [serve args...]    Glyd's engine (the binary built by build.sh), in the GPU job's image
#        session.sh TAG vllm  SNAPSHOT_DIR  USERS MODE PROMPTS [vllm args...]     vLLM of the Python environment already on the machine, same image, the home read only
#        session.sh TAG llama GGUF          USERS MODE PROMPTS [llama-server args...]  llama.cpp's server as built in the CI cache
# MODE: bench (load.py with USERS users) or load (the start alone). The work directory is /w in the container; its hub/ is the Hub cache, gguf/ the GGUF files.
# Waits (up to 30 minutes each) for the lock and for the card to have 2,000 MiB or less in use. Writes out/run-TAG.log, out/TAG.tsv, out/serve-TAG.log.
set -uo pipefail
W=${W:?the work directory on the machine}
TAG=$1; KIND=$2; MODEL=$3; USERS=$4; MODE=$5; PROMPTS=$6; shift 6
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
PORT=8411
C=exact-serve
mkdir -p $W/out $W/home $W/refhome
busy() { read -r _ a b c d e f g h _ < /proc/stat; sleep 1; read -r _ a2 b2 c2 d2 e2 f2 g2 h2 _ < /proc/stat; t=$((a2 + b2 + c2 + d2 + e2 + f2 + g2 + h2 - a - b - c - d - e - f - g - h)); echo $(( (t - (d2 + e2 - d - e)) * 100 / t )); }
state() { echo "$1: containers [$(docker ps --format '{{.Names}}' | cut -c1-24 | tr '\n' ' ')] gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader) load $(cut -d' ' -f1-3 /proc/loadavg) $(date -u +%FT%TZ) cpu busy $(busy)% gpu processes [$(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | sed 's|.*/||' | tr '\n' ';')]"; }
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $TAG $KIND $MODEL users=$USERS mode=$MODE $*"
    for _ in $(seq 1 180); do
      [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break
      sleep 10
    done
    # (CLEAN=1: also waits, up to 40 minutes a session and 3 hours over all sessions, until no other process holds the card (320 MiB or less in
    # use) and under 6% of the machine's 32 threads are busy: CI's jobs share the machine, and its tests take the card for seconds at a time)
    if [ "${CLEAN:-0}" = 1 ]; then
      for _ in $(seq 1 400); do
        [ "$(cat $W/waited 2> /dev/null || echo 0)" -ge 10800 ] && break
        [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 320 ] && [ "$(busy)" -le 6 ] && break
        sleep 5; echo $(( $(cat $W/waited 2> /dev/null || echo 0) + 6 )) > $W/waited
      done
    fi
# (CI's GPU job does not take the lock and reads the card only at its start: no run begins while one is in progress on the machine's GPU runner, up to an hour's wait;
    # whether one is running when this run ends is written to out/ci-overlap.log)
    ci_busy() { pgrep -f "actions-runners/surya-koritala-glyd/bin/Runner.Worker" > /dev/null; }
    for _ in $(seq 1 360); do ci_busy || break; sleep 10; done
    for _ in $(seq 1 180); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -le 2000 ] && break; sleep 10; done
    state "before the start"
    t0=$EPOCHREALTIME
    case $KIND in
      glyd) docker run -d --name $C --gpus all --memory=40g --memory-swap=40g --network host -v glyd-ci-cache:/cache:ro -v $W:/w \
              -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 ${PROF:+-e GLYD_PROF=1} ${TRACE:+-e GLYD_ENGINE_TRACE_SCHED=1} ${ENGINE_ENV:+-e $ENGINE_ENV} $IMG /w/bin/${BIN:?the binary of build.sh} serve "$MODEL" --port $PORT "$@" ;;
      vllm) docker run -d --name $C --gpus all --memory=40g --memory-swap=40g --network host --ipc host -v glyd-ci-cache:/cache:ro -v $W:/w \
              -v $HOME:$HOME:ro -e HOME=/w/refhome -e HF_HOME=/w/refhome/hf -e HF_HUB_OFFLINE=1 -e VLLM_USE_FLASHINFER_SAMPLER=0 -e VLLM_PLUGINS=none \
              -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 $IMG \
              $HOME/glyd-env/bin/python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name ref --port $PORT "$@" ;;
      llama) docker run -d --name $C --gpus all --memory=40g --memory-swap=40g --network host -v glyd-ci-cache:/cache:ro -v $W:/w \
              -e HOME=/w/refhome -e LD_LIBRARY_PATH=/cache/llama.cpp-build/llama.cpp/build/bin $IMG \
              /cache/llama.cpp-build/llama.cpp/build/bin/llama-server -m "$MODEL" --port $PORT --host 127.0.0.1 "$@" ;;
    esac
    ready=0
    for _ in $(seq 1 12000); do
      curl -sf --max-time 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && { ready=1; break; }
      [ "$(docker inspect -f '{{.State.Running}}' $C 2> /dev/null)" = true ] || break
      sleep 0.1
    done
    if [ $ready = 1 ]; then
      t1=$EPOCHREALTIME
      name=$(curl -s http://127.0.0.1:$PORT/v1/models | jq -r '.data[0].id')
      # (the first token: one new token after the last short prompt of the file, which load.py never sends)
      code=$(jq -c --arg m "$name" '{model:$m,prompt:.short[-1],max_tokens:1,temperature:0}' $PROMPTS | curl -s -o $W/out/first-$TAG.json -w '%{http_code}' --max-time 600 -H 'Content-Type: application/json' -d @- http://127.0.0.1:$PORT/v1/completions)
      t2=$EPOCHREALTIME
      awk -v a=$t0 -v b=$t1 -v c=$t2 -v h=$code 'BEGIN { printf "seconds from the start of the container: to the first answer of /v1/models %.1f, to the end of a first request of one token %.1f (http %s)\n", b - a, c - a, h }'
      echo "served as: $name"
      echo "gpu with the model loaded: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
      if [ $MODE = bench ]; then
        ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 0.5; done > $W/out/mem-$TAG.txt ) & sampler=$!
        state "before the requests"
        timeout 3000 python3 $W/scripts/${CLIENT:-load.py} http://127.0.0.1:$PORT "$name" $KIND $PROMPTS $USERS $W/out/$TAG.tsv
        echo "client rc=$?"
        # (PROF=1, Glyd only: the server times its passes by operation on the GPU, docs/bench.md; such a session's speeds are not the record's)
        [ -n "${PROF:-}" ] && curl -s --max-time 20 http://127.0.0.1:$PORT/v1/glyd/prof > $W/out/prof-$TAG.json
        state "after the requests"
        kill $sampler 2> /dev/null
        echo "gpu, the most seen during the requests: $(sort -n $W/out/mem-$TAG.txt | tail -1) MiB"; rm -f $W/out/mem-$TAG.txt
      fi
    else
      echo "the server did not come up"
    fi
    docker logs $C > $W/out/serve-$TAG.log 2>&1
    docker stop -t 20 $C > /dev/null; docker rm $C > /dev/null
    state "after the stop"
    ci_busy && echo "$TAG: a CI GPU job was in progress when this run ended $(date -u +%FT%TZ)" >> $W/out/ci-overlap.log
    echo "== end"
  } > $W/out/run-$TAG.log 2>&1
) 9> ${GPU_LOCK:?the lock file that the users of the GPU share}
