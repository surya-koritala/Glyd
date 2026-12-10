#!/bin/bash
# One server start and its requests, as one locked run on the GPU machine: `glyd-engine serve MODEL FLAGS` in a container of the GPU job's image, the
# card's memory read every 2 s from before the start to the end, /v1/glyd/info once it answers, CLIENT (a shell line run here, URL set) for the requests,
# /stats after them, the server's log.
# usage: [SENV="NAME=VALUE ..."] CLIENT="..." lc.sh RUN MODEL [SERVE FLAGS...]
#   QW: the work directory (hf/, home/, tmp/, out/, scripts/ in it); E: the engine. Writes out/RUN-*.
set -uo pipefail
QW=${QW:-$PWD}
E=${E:?the engine, built from main as the GPU job builds it}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
run=${1:?RUN}; model=${2:?MODEL}; shift 2
if [ -z "${LOCKED:-}" ]; then
  exec env LOCKED=1 ~/bin/gpu-run long-context -- bash "$0" "$run" "$model" "$@"
fi
PORT=18842; URL=http://127.0.0.1:$PORT; o=$QW/out/$run
envs=(); for kv in ${SENV:-}; do envs+=(-e "$kv"); done
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 2000 > "$o-mem.txt" & smi=$!
sleep 2
echo "$(date -u +%FT%TZ) $run: serve $model $* ${SENV:-}" | tee "$o-run.txt"
t0=$(date +%s)
docker run -d --name "lc-$run" --gpus all --network host --user "$(id -u):$(id -g)" -v "$QW:$QW" -v "$(dirname "$E"):$(dirname "$E"):ro" \
  -e HF_HOME="$QW/hf" -e HOME="$QW/home" -e TMPDIR="$QW/tmp" "${envs[@]}" $IMG $E serve "$model" --host 127.0.0.1 --port $PORT "$@" > /dev/null
up=""
for i in $(seq 900); do
  curl -sf -o /dev/null "$URL/v1/models" && { up=1; break; }
  [ "$(docker inspect -f '{{.State.Running}}' "lc-$run" 2>/dev/null)" = true ] || break
  sleep 2
done
echo "up: ${up:-no} after $(($(date +%s) - t0)) s" | tee -a "$o-run.txt"
if [ -n "$up" ]; then
  curl -s "$URL/v1/glyd/info" > "$o-info.json"
  export URL QW
  bash -c "${CLIENT:-true}" 2>&1 | tee -a "$o-run.txt"
  curl -s "$URL/stats" > "$o-stats.json"
fi
docker logs "lc-$run" > "$o-serve.log" 2>&1
docker rm -f "lc-$run" > /dev/null
kill $smi
echo "$(date -u +%FT%TZ) end, $(($(date +%s) - t0)) s; card before the start $(head -n 1 "$o-mem.txt") MiB, most $(sort -n "$o-mem.txt" | tail -n 1) MiB" | tee -a "$o-run.txt"
