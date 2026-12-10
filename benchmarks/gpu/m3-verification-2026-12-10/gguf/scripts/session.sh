#!/bin/bash
# One server, the prompts asked of it, the server stopped. The caller runs it through the machine's GPU queue (gpu-run, which takes the GPU lock).
# usage: session.sh TAG glyd FILE.gguf[:LEVEL] [serve args...]    Glyd's engine ($E, libglyd_gpu_cuda13.so beside it) in the GPU job's image
#        session.sh TAG llama FILE.gguf [llama-server args...]     llama.cpp's server from its official image ($LIMG)
# The work directory is /w in the container: its gguf/ holds the files, f32/ llama.cpp's F32 rewrites.
# env: PROMPTS (default $W/prompts.jsonl), TOPK (5), NEW (64), EXTRA (JSON merged into each request), CHATEXTRA (into each chat request),
#      AFTER_READY (a command run once the server answers, before the prompts)
set -uo pipefail
W=${W:?the work directory on the machine}
TAG=$1; KIND=$2; MODEL=$3; shift 3
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
LIMG=${LIMG:-ghcr.io/ggml-org/llama.cpp:full-cuda}
PORT=8392
mkdir -p $W/out $W/home
{
  echo "== $TAG $KIND $MODEL $* $(date -u +%FT%TZ)"
  echo "containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  echo "gpu at the start: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader); $(uptime)"
  t0=$EPOCHREALTIME
  case $KIND in
    glyd) E=${E:?the engine binary}; ED=$(dirname $E)
          docker run -d --name g842-serve --gpus all --memory=24g --memory-swap=24g --network host --user $(id -u):$(id -g) -v $W:/w -v $ED:$ED:ro \
            -e HOME=/w/home -e HF_HUB_OFFLINE=1 $IMG $E serve "$MODEL" --port $PORT "$@"
          up=/v1/models ;;
    llama) docker run -d --name g842-serve --gpus all --memory=24g --memory-swap=24g --network host --user $(id -u):$(id -g) -v $W:/w \
            --entrypoint /app/llama-server $LIMG -m "$MODEL" --port $PORT --host 127.0.0.1 "$@"
          up=/health ;;
  esac
  ready=0
  for _ in $(seq 1 1200); do
    curl -sf --max-time 2 http://127.0.0.1:$PORT$up > /dev/null 2>&1 && { ready=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' g842-serve 2> /dev/null)" = true ] || break
    sleep 0.5
  done
  if [ $ready = 1 ]; then
    echo "seconds from the start of the container to the first answer of $up: $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.1f", b - a }')"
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
  docker logs g842-serve > $W/out/serve-$TAG.log 2>&1
  docker stop -t 20 g842-serve > /dev/null; docker rm g842-serve > /dev/null
  echo "gpu at the end: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  echo "== end $(date -u +%FT%TZ)"
} > $W/out/run-$TAG.log 2>&1
echo done >> $W/out/run-$TAG.log
