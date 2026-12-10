#!/bin/bash
# One server session on the L4: `glyd-engine serve MODEL` in the GPU job's image (its own container, the host's network), then CMD on the host
# with $URL set to the server, then the server stopped. Run it under the machine's GPU queue: `gpu-run NAME -- bash session.sh 'CMD'`.
#   MODEL  (default Qwen/Qwen4-35B-A3B:wren)   ARGS (default --context 65536 --users 2)   TAG (the log's name)   PORT (default 18282)
# V is the work directory: bin/glyd-engine (main as built for the run), hf/ (the Hub cache, read offline), out/ (logs).
set -uo pipefail
V=${V:?the work directory}
MODEL=${MODEL:-Qwen/Qwen4-35B-A3B:wren}
ARGS=${ARGS:---context 65536 --users 2}
PORT=${PORT:-18282}
LOG=$V/out/serve-${TAG:-session}.log
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
docker rm -f check-serve > /dev/null 2>&1
docker run -d --name check-serve --gpus all --network host -v "$V:$V" -e HF_HOME="$V/hf" -e HOME="$V/home" -e HF_HUB_OFFLINE=1 $IMG \
  bash -c "$V/bin/glyd-engine serve $MODEL --port $PORT $ARGS --yes > $LOG 2>&1" > /dev/null
t0=$(date +%s)
for _ in $(seq 1 900); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break
  [ "$(docker inspect -f '{{.State.Running}}' check-serve 2> /dev/null)" = true ] || { echo "== the server ended before it was ready"; tail -n 30 "$LOG"; exit 1; }
  sleep 2
done
echo "== $(date -u +%FT%TZ) ready after $(( $(date +%s) - t0 )) s: $MODEL $ARGS"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | sed 's/^/== card in use: /'
export URL="http://127.0.0.1:$PORT"
bash -c "$1"
rc=$?
docker stop -t 20 check-serve > /dev/null 2>&1
docker rm -f check-serve > /dev/null 2>&1
echo "== $(date -u +%FT%TZ) done, status $rc"
exit $rc
