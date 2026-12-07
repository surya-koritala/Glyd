#!/bin/bash
# One server under the machine's GPU lock, the prompts asked of it, the server stopped.
# usage: session.sh TAG glyd MODEL[:LEVEL] [serve args...]      Glyd's engine (the binary built by build.sh), in the GPU job's image
#        session.sh TAG vllm SNAPSHOT_DIR [vllm args...]        vLLM of the environment already on the machine (~/glyd-env), in the same image, the home read only
#        session.sh TAG llama GGUF [llama-server args...]       llama.cpp's server as built in the CI cache
# The work directory is /w in the container: its hub/ is the Hub cache (the release fetched by pull.sh), its gguf/ holds the GGUF file.
# env: PROMPTS (default $W/prompts.jsonl), TOPK (5), NEW (64), EXTRA (JSON merged into each request), CHATEXTRA (into each chat request),
#      AFTER_READY (a command run once the server answers, before the prompts)
set -uo pipefail
W=${W:?the work directory on the machine}
TAG=$1; KIND=$2; MODEL=$3; shift 3
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
PORT=8392
mkdir -p $W/out $W/home $W/refhome
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  {
    echo "== $TAG $KIND $MODEL $* $(date -u +%FT%TZ)"
    echo "containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
    echo "gpu at the start: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader); $(uptime)"
    t0=$EPOCHREALTIME
    case $KIND in
      glyd) docker run -d --name q178-serve --gpus all --memory=24g --memory-swap=24g --network host -v glyd-ci-cache:/cache:ro -v $W:/w \
              -e HOME=/w/home -e HF_HUB_CACHE=/w/hub $( [ "${ONLINE:-}" = 1 ] || printf -- "-e HF_HUB_OFFLINE=1") $IMG /w/target/release/glyd-engine serve "$MODEL" --port $PORT "$@" ;;
      vllm) docker run -d --name q178-serve --gpus all --memory=24g --memory-swap=24g --network host --ipc host -v glyd-ci-cache:/cache:ro -v $W:/w \
              -v $HOME:$HOME:ro -e HOME=/w/refhome -e HF_HOME=/w/refhome/hf $( [ "${ONLINE:-}" = 1 ] || printf -- "-e HF_HUB_OFFLINE=1") -e VLLM_USE_FLASHINFER_SAMPLER=0 -e VLLM_PLUGINS=none \
              -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 $IMG \
              $HOME/glyd-env/bin/python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name ref --port $PORT "$@" ;;
      llama) docker run -d --name q178-serve --gpus all --memory=24g --memory-swap=24g --network host -v glyd-ci-cache:/cache:ro -v $W:/w \
              -e HOME=/w/refhome -e LD_LIBRARY_PATH=/cache/llama.cpp-build/llama.cpp/build/bin $IMG \
              /cache/llama.cpp-build/llama.cpp/build/bin/llama-server -m "$MODEL" --port $PORT --host 127.0.0.1 "$@" ;;
    esac
    ready=0
    for _ in $(seq 1 1200); do
      curl -sf --max-time 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && { ready=1; break; }
      [ "$(docker inspect -f '{{.State.Running}}' q178-serve 2> /dev/null)" = true ] || break
      sleep 0.5
    done
    if [ $ready = 1 ]; then
      echo "seconds from the start of the container to the first answer of /v1/models: $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.1f", b - a }')"
      echo "gpu with the model loaded: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
      name=$(curl -s http://127.0.0.1:$PORT/v1/models | jq -r '.data[0].id')
      echo "served as: $name"
      [ -n "${AFTER_READY:-}" ] && bash -c "$AFTER_READY" || true
      asker=ask.sh; [ $KIND = llama ] && asker=ask_llama.sh
      timeout 3000 bash $W/$asker http://127.0.0.1:$PORT "$name" ${PROMPTS:-$W/prompts.jsonl} $W/out/$TAG ${TOPK:-5} ${NEW:-64} "${EXTRA:-{\}}" "${CHATEXTRA:-{\}}"
      echo "client rc=$?"
      echo "gpu after the prompts: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    else
      echo "the server did not come up"
    fi
    echo "containers at the end: $(docker ps --format '{{.Names}}' | tr '\n' ' '); $(uptime)"
    docker logs q178-serve > $W/out/serve-$TAG.log 2>&1
    docker stop -t 20 q178-serve > /dev/null; docker rm q178-serve > /dev/null
    echo "gpu at the end: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    echo "== end $(date -u +%FT%TZ)"
  } > $W/out/run-$TAG.log 2>&1
) 9> ${GPU_LOCK:?the machine's GPU lock file}
echo done >> $W/out/run-$TAG.log
