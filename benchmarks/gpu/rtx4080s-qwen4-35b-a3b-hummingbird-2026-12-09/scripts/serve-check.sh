#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target); LOCK: the machine's GPU lock file
# serve DIR on the card (under the lock): the time to ready, a chat reply and a tool call; then stop. $1: a tag for the logs
cd $W
tag=${1:-1}; port=8123
lib=$(ls $W/target/gpu-*/libglyd_gpu_cuda*.so | grep -v tmp | head -1)
docker rm -f q4hb-serve >/dev/null 2>&1
t0=$(date +%s.%N)
docker run -d --name q4hb-serve --gpus all --memory=46g --memory-swap=46g --network host --user $(id -u):$(id -g) -v $W:/w -w /w \
  -e HOME=/w/home -e HF_HOME=/w/hf -e GLYD_GPU_LIB=/w/${lib#$W/} \
  nvidia/cuda:13.0.3-devel-ubuntu24.04 /w/target/release/glyd-engine serve /w/q4hb --yes --port $port ${SERVE_ARGS} >/dev/null
ok=0
for i in $(seq 1 600); do
  curl -sf localhost:$port/v1/models >/dev/null 2>&1 && { ok=1; break; }
  docker inspect -f "{{.State.Running}}" q4hb-serve 2>/dev/null | grep -q true || break
  sleep 1
done
t1=$(date +%s.%N)
docker logs q4hb-serve > serve-$tag.log 2>&1
echo "start $tag: ready=$ok after $(echo "$t1 - $t0" | bc) s"
if [ $ok = 1 ]; then
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  free -g | head -2 | tail -1
  python3 -I ask.py $port $tag
fi
docker logs q4hb-serve > serve-$tag.log 2>&1
docker rm -f q4hb-serve >/dev/null
grep -iE "ready|plan|level|took|error|refus" serve-$tag.log | head -20
