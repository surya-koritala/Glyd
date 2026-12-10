#!/bin/bash
# One server, the prompts asked of it, the server stopped. Run it under gpu-run (the machine's GPU queue and lock), as run.sh does.
# usage: session.sh TAG glyd MODEL[:LEVEL] [serve args...]       the engine built by build.sh (#980's head), in the GPU job's image
#        session.sh TAG vllm SNAPSHOT_DIR [vllm serve args...]   vLLM 0.35.0, its official image (vllm/vllm-openai:v0.35.0)
#        session.sh TAG sglang SNAPSHOT_DIR [launch_server args...]  SGLang 1.0.0, its official image (lmsysorg/sglang:v1.0.0-runtime); asked
#                                                                    through its own route (ask_sglang.sh), IDS only
# env: W (the work directory, mounted at the same path in every container), IDS (a prompts file of token ids, mkids.sh's form),
#      TOK=1 (first the token ids the server makes of prompts.jsonl: out/TAG.tok.jsonl; with IDS=@ those ids are the prompts asked, written to
#      out/TAG.prompts-ids.jsonl), AGAIN=1 (the ids asked a second time: out/TAG-again), MEM (the container's memory, default 26g),
#      PIPX (a package SGLang's container installs from PyPI before its server starts: bitsandbytes, which its image lacks),
#      WAIT (seconds to wait for the server, default 1200), VLOG (vLLM's log level, default DEBUG: its kernel choices are logged at that level)
set -uo pipefail
W=${W:?the work directory}
TAG=$1; KIND=$2; MODEL=$3; shift 3
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04; VIMG=vllm/vllm-openai:v0.35.0; SIMG=lmsysorg/sglang:v1.0.0-runtime
E=${E:-$W/target/release/glyd-engine}
PORT=8497; NAME=quantized-serve
mkdir -p $W/out $W/home $W/refhome
{
  echo "== $TAG $KIND $MODEL $* $(date -u +%FT%TZ)"
  echo "containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  echo "gpu at the start: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader); $(uptime)"
  t0=$EPOCHREALTIME
  case $KIND in
    glyd) docker run -d --name $NAME --gpus all --memory=${MEM:-26g} --memory-swap=${MEM:-26g} --network host -v $W:$W \
            -e HOME=$W/home -e HF_HUB_CACHE=$W/hub -e HF_HUB_OFFLINE=1 $IMG $E serve "$MODEL" --port $PORT "$@" ;;
    vllm) docker run -d --name $NAME --gpus all --memory=${MEM:-26g} --memory-swap=${MEM:-26g} --network host --ipc host -v $W:$W \
            -e HOME=$W/refhome -e HF_HOME=$W/refhome/hf -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
            -e VLLM_LOGGING_LEVEL=${VLOG:-DEBUG} --entrypoint vllm $VIMG \
            serve "$MODEL" --served-model-name ref --port $PORT --host 127.0.0.1 "$@" ;;
    sglang) docker run -d --name $NAME --gpus all --memory=${MEM:-26g} --memory-swap=${MEM:-26g} --network host --ipc host -v $W:$W \
            -e HOME=$W/refhome -e HF_HOME=$W/refhome/hf -e HF_HUB_OFFLINE=1 -e SGLANG_DISABLE_TELEMETRY=1 -e DO_NOT_TRACK=1 -e PIPX="${PIPX:-}" --entrypoint bash $SIMG \
            -c '[ -z "$PIPX" ] || { pip install --no-cache-dir -q "$PIPX" && pip list 2> /dev/null | grep -i -- "${PIPX%%[<>=]*}"; }; exec python3 -m sglang.launch_server "$@"' sglang \
            --model-path "$MODEL" --served-model-name ref --port $PORT --host 127.0.0.1 "$@" ;;
  esac
  ready=0
  for _ in $(seq 1 $((2 * ${WAIT:-1200}))); do
    curl -sf --max-time 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && { ready=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' $NAME 2> /dev/null)" = true ] || break
    sleep 0.5
  done
  if [ $ready = 1 ]; then
    echo "seconds from the start of the container to the first answer of /v1/models: $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.1f", b - a }')"
    echo "gpu with the model loaded: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); host memory: $(free -m | awk '/Mem:/ {print $3 " MiB used, " $7 " available"}')"
    name=$(curl -s http://127.0.0.1:$PORT/v1/models | jq -r '.data[0].id')
    echo "served as: $name"
    [ $KIND = glyd ] && curl -s http://127.0.0.1:$PORT/v1/glyd/info > $W/out/info-$TAG.json
    [ "${TOK:-0}" = 1 ] && { bash $W/tok.sh http://127.0.0.1:$PORT "$name" $W/prompts.jsonl $W/out/$TAG.tok.jsonl; echo "tokenize rc=$?"; }
    [ "${IDS:-}" = @ ] && { bash $W/mkids.sh $W/out/$TAG.tok.jsonl > $W/out/$TAG.prompts-ids.jsonl; IDS=$W/out/$TAG.prompts-ids.jsonl; }
    if [ -n "${IDS:-}" ] && [ $KIND = sglang ]; then
      timeout 3000 bash $W/ask_sglang.sh http://127.0.0.1:$PORT $IDS $W/out/$TAG 5 64; echo "client rc=$?"
      [ "${AGAIN:-0}" = 1 ] && { timeout 3000 bash $W/ask_sglang.sh http://127.0.0.1:$PORT $IDS $W/out/$TAG-again 5 64; echo "client again rc=$?"; }
    elif [ -n "${IDS:-}" ]; then
      timeout 3000 bash $W/ask.sh http://127.0.0.1:$PORT "$name" $IDS $W/out/$TAG 5 64; echo "client rc=$?"
      [ "${AGAIN:-0}" = 1 ] && { timeout 3000 bash $W/ask.sh http://127.0.0.1:$PORT "$name" $IDS $W/out/$TAG-again 5 64; echo "client again rc=$?"; }
    fi
    echo "gpu after the prompts: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  else
    echo "the server did not come up"
  fi
  echo "containers at the end: $(docker ps --format '{{.Names}}' | tr '\n' ' '); $(uptime)"
  docker logs $NAME > $W/out/serve-$TAG.log 2>&1
  docker stop -t 20 $NAME > /dev/null; docker rm $NAME > /dev/null
  echo "gpu at the end: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  echo "== end $(date -u +%FT%TZ)"
} > $W/out/run-$TAG.log 2>&1
