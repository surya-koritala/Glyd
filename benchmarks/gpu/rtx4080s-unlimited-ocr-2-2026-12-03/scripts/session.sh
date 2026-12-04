#!/bin/bash
# One start of `glyd-engine serve MODEL[:LEVEL]` under the machine's GPU lock, in the GPU job's image, as a user starts it (no option but the port; the Hub
# cache is the GPU job's, offline, so nothing is fetched): the packed-copy cache before and after, the seconds to ready, the GPU memory, the prompts
# streamed (time.sh: first token, tokens a second), the prompts twice more with their token ids and log-probabilities (ask.sh), one chat, the server stopped.
# usage: session.sh TAG MODEL[:LEVEL] [serve args...]    env: STREAMED (the tokens a streamed completion makes; 64)
set -uo pipefail
W=${W:-$HOME/glyd-scratch/ocr2rec}
TAG=$1; MODEL=$2; shift 2
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
PORT=8397; URL=http://127.0.0.1:$PORT
PROMPTS=${PROMPTS:-$W/prompts-doc.jsonl}
mkdir -p $W/out $W/home
cache() { echo "packed-copy cache ($1): $(du -sb $W/home/.cache 2> /dev/null | cut -f1 || true) bytes"; TZ=UTC find $W/home/.cache -type f -printf '  %s %TY-%Tm-%TdT%TH:%TM:%.2TSZ %P\n' 2> /dev/null | sort -k3 | awk '{ n++; if (n <= 40) print } END { if (n > 40) print "  ... " n " files" }'; }
load() { echo "$1: containers: $(docker ps --format '{{.Names}}' | grep -v '^ocr2rec-' | tr '\n' ' '); gpu: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader); load: $(cut -d' ' -f1-3 /proc/loadavg); $(date -u +%FT%TZ)"; }
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $TAG: glyd-engine serve $MODEL --port $PORT $*"
    load start
    cache before
    t0=$EPOCHREALTIME
    docker run -d --name ocr2rec-serve --gpus all --memory=24g --memory-swap=24g --network host -v glyd-ci-cache:/cache:ro -v $W:/w \
      -e HOME=/w/home -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 $IMG /w/target/release/glyd-engine serve "$MODEL" --port $PORT "$@" > /dev/null
    ready=0
    for _ in $(seq 1 2400); do
      curl -sf --max-time 2 $URL/v1/models > /dev/null 2>&1 && { ready=1; break; }
      [ "$(docker inspect -f '{{.State.Running}}' ocr2rec-serve 2> /dev/null)" = true ] || break
      sleep 0.25
    done
    t1=$EPOCHREALTIME
    if [ $ready = 1 ]; then
      echo "ready after $(awk -v a=$t0 -v b=$t1 'BEGIN { printf "%.1f", b - a }') s (from the container's start to the first answer of /v1/models, asked every 0.25 s)"
      load "model loaded"
      name=$(curl -s $URL/v1/models | jq -r '.data[0].id')
      echo "served as: $name"
      bash $W/time.sh $URL "$name" $PROMPTS ${STREAMED:-64} 2 > $W/out/$TAG.time.tsv 2>&1
      load "after the streamed prompts"
      for r in a b; do timeout 1200 bash $W/ask.sh $URL "$name" $PROMPTS $W/out/$TAG.$r 5 64; echo "ask $r rc=$?"; done
      jq -cn --arg m "$name" '{model:$m,messages:[{role:"user",content:"What is the capital of France? Answer in one short sentence."}],temperature:0,max_tokens:256,seed:0,logprobs:true,top_logprobs:1,return_token_ids:true,return_tokens_as_token_ids:true}' \
        | curl -sS --max-time 300 -H 'Content-Type: application/json' -d @- $URL/v1/chat/completions > $W/out/$TAG.chat.json
      echo "chat rc=$?"
      load "after the prompts"
    else
      echo "the server did not come up ($(awk -v a=$t0 -v b=$t1 'BEGIN { printf "%.1f", b - a }') s)"
    fi
    docker logs ocr2rec-serve > $W/out/$TAG.serve.log 2>&1
    docker stop -t 20 ocr2rec-serve > /dev/null; docker rm ocr2rec-serve > /dev/null
    cache after
    load end
  } > $W/out/$TAG.run.log 2>&1
) 9> $HOME/glyd-scratch/gpu.lock
