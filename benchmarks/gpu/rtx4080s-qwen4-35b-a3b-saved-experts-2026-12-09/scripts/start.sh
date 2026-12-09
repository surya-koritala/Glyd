#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target)
# serve MODEL on the card (run under the GPU lock): the time from the command to the API answering, one chat request, then stop.
# $1: a tag for the logs; $2: the model; $3: the most seconds to wait for the API
cd $W
tag=$1; model=$2; most=${3:-900}; port=8131
lib=$(ls $W/target/gpu-*/libglyd_gpu_cuda*.so | grep -v tmp | head -1)
docker rm -f hbauto-serve >/dev/null 2>&1
t0=$(date +%s.%N)
docker run -d --name hbauto-serve --gpus all --memory=46g --memory-swap=46g --network host --user $(id -u):$(id -g) -v $W:/w -w /w \
  -e HOME=/w/home -e HF_HOME=/w/hf -e GLYD_GPU_LIB=/w/${lib#$W/} \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/target/release/glyd-engine serve $model --yes --port $port >/dev/null
ok=0
for i in $(seq 1 $most); do
  curl -sf localhost:$port/v1/models >/dev/null 2>&1 && { ok=1; break; }
  docker inspect -f "{{.State.Running}}" hbauto-serve 2>/dev/null | grep -q true || break
  sleep 1
done
t1=$(date +%s.%N)
echo "start $tag: ready=$ok after $(echo "$t1 - $t0" | bc) s"
if [ $ok = 1 ]; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  free -g | head -2 | tail -1
  q0=$(date +%s.%N)
  curl -s localhost:$port/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' > reply-$tag.json
  echo "reply in $(echo "$(date +%s.%N) - $q0" | bc) s: $(grep -o '"content":"[^"]*"' reply-$tag.json | head -1)"
fi
docker logs hbauto-serve > serve-$tag.log 2>&1
docker rm -f hbauto-serve >/dev/null
grep -iE "ready in|packing|packed|counting|counted|made in|making|tokens counted|loaded|plan:|level|refus|error|disk" serve-$tag.log | head -40
