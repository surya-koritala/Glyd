#!/bin/bash
# One server, the prompt files asked of it, the server stopped. Run under the machine's GPU queue:  gpu-run NAME -- bash session.sh ...
# usage: session.sh LABEL KIND MODEL "TAG=PROMPTS_FILE ..." [server args...]
#   KIND glyd     Glyd's engine as built by build.sh, in the GPU job's image; MODEL is REPO:LEVEL
#        vllm030  vLLM 0.30.0 of the machine's existing Python environment (read only), in the GPU job's image; MODEL the snapshot directory
#        vllm     vLLM's official image ($VLLM_IMAGE); MODEL the snapshot directory
#        sglang   SGLang's official image ($SGLANG_IMAGE); MODEL the snapshot directory
#        llama    llama.cpp's official image ($LLAMA_IMAGE); MODEL the GGUF file
# The work directory is /w in every container: hub/ the releases (pull.sh), gguf/ the converted files, out/ the results.
# env: TOPK (5), NEW (64), CHATEXTRA (JSON merged into chat requests)
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd)   # the work directory: where the scripts are (gpu-run has a W of its own)
LABEL=$1; KIND=$2; MODEL=$3; JOBS=$4; shift 4
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0-x86_64}
SGLANG_IMAGE=${SGLANG_IMAGE:-lmsysorg/sglang:v1.0.0-runtime}
LLAMA_IMAGE=${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda}
GLYD_BIN=${GLYD_BIN:-/w/target/release/glyd-engine}   # on the L4 machine: the engine built for this pass, mounted read only (l4.sh)
read -ra GLYD_MOUNT <<< "${GLYD_MOUNT:-}"
PORT=18742; C=refs-serve
mkdir -p $W/out $W/home $W/refhome
COMMON=(--name $C --gpus all --memory=28g --memory-swap=28g --network host --ipc host -v $W:/w -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e DO_NOT_TRACK=1)
{
  echo "== $LABEL $KIND $MODEL $* $(date -u +%FT%TZ)"
  echo "containers at the start: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"
  echo "gpu at the start: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader); $(uptime)"
  t0=$EPOCHREALTIME
  case $KIND in
    glyd) docker run -d "${COMMON[@]}" "${GLYD_MOUNT[@]}" -v glyd-ci-cache:/cache:ro -e HOME=/w/home -e HF_HUB_CACHE=/w/hub $IMG \
            $GLYD_BIN serve "$MODEL" --port $PORT "$@" ;;
    vllm030) docker run -d "${COMMON[@]}" -v $HOME:$HOME:ro -e HOME=/w/refhome -e HF_HOME=/w/refhome/hf -e VLLM_USE_FLASHINFER_SAMPLER=0 \
            -e VLLM_PLUGINS=none -e VLLM_NO_USAGE_STATS=1 $IMG \
            $HOME/glyd-env/bin/python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name ref --port $PORT "$@" ;;
    vllm) docker run -d "${COMMON[@]}" -e HOME=/w/refhome -e HF_HOME=/w/refhome/hf -e VLLM_NO_USAGE_STATS=1 --entrypoint python3 $VLLM_IMAGE \
            -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name ref --port $PORT "$@" ;;
    sglang) docker run -d "${COMMON[@]}" -e HOME=/w/refhome -e HF_HOME=/w/refhome/hf -e SGLANG_DISABLE_REQUEST_LOGGING=1 $SGLANG_IMAGE \
            python3 -m sglang.launch_server --model-path "$MODEL" --served-model-name ref --host 127.0.0.1 --port $PORT "$@" ;;
    llama) docker run -d "${COMMON[@]}" -e HOME=/w/refhome --entrypoint /app/llama-server $LLAMA_IMAGE \
            -m "$MODEL" --host 127.0.0.1 --port $PORT "$@" ;;
  esac
  ready=0
  for _ in $(seq 1 1200); do
    curl -sf --max-time 2 http://127.0.0.1:$PORT/v1/models > /dev/null 2>&1 && { ready=1; break; }
    [ "$(docker inspect -f '{{.State.Running}}' $C 2> /dev/null)" = true ] || break
    sleep 0.5
  done
  if [ $ready = 1 ]; then
    echo "seconds from the start of the container to the first answer of /v1/models: $(awk -v a=$t0 -v b=$EPOCHREALTIME 'BEGIN { printf "%.1f", b - a }')"
    echo "gpu with the model loaded: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
    name=$(curl -s http://127.0.0.1:$PORT/v1/models | jq -r '.data[0].id')
    echo "served as: $name"
    case $KIND in sglang) asker=ask_sglang.sh ;; llama) asker=ask_llama_ids.sh ;; *) asker=ask.sh ;; esac
    for job in $JOBS; do
      tag=${job%%=*}; prompts=${job#*=}
      timeout 3000 bash $W/$asker http://127.0.0.1:$PORT "$name" $prompts $W/out/$tag ${TOPK:-5} ${NEW:-64} '{}' "${CHATEXTRA:-{\}}"
      echo "$tag: client rc=$?"
    done
    echo "gpu after the prompts: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  else
    echo "the server did not come up"
  fi
  echo "containers at the end: $(docker ps --format '{{.Names}}' | tr '\n' ' '); $(uptime)"
  docker logs $C > $W/out/serve-$LABEL.log 2>&1
  docker stop -t 20 $C > /dev/null; docker rm $C > /dev/null
  echo "gpu at the end: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
  echo "== end $(date -u +%FT%TZ)"
} > $W/out/run-$LABEL.log 2>&1
