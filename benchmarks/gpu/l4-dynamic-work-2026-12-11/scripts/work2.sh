#!/bin/bash
# work2.sh MODEL LEVEL OUT CTX USERS EACH: fit with CTX and USERS on this machine, serve its plan, then USERS prompts of EACH tokens at once (filling the
# pools), then the largest picture; /v1/glyd/info's memory and the card at each step; nvidia-smi every 200 ms. Run under the machine's GPU lock.
# E: the engine; W: a folder with longask.py, ask.py (../../l4-minicpm-v-tower-room-2026-12-11/scripts) and img/bound.png.
set -u
E=${E:?the engine}; W=${W:?the folder of the scripts}; MODEL=$1; LEVEL=$2; OUT=$3; CTX=$4; U=$5; EACH=$6; PORT=8793
mkdir -p $OUT
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
info() { curl -s http://127.0.0.1:$PORT/v1/glyd/info | jq -c "{m: (.memory | {engine_bytes, weights_bytes, kv_bytes, state_bytes, scratch_bytes, peak_bytes, device_free_bytes})}"; }
echo "== $(date -u +%FT%TZ) $MODEL:$LEVEL --context $CTX --users $U; gpu used $(gpu) MiB; others $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
$E fit $MODEL:$LEVEL --users $U --context $CTX --json > $OUT/fit.json 2> $OUT/fit.err; $E fit $MODEL:$LEVEL --users $U --context $CTX > $OUT/fit.txt 2>&1
jq -c "{level, context, users, chunk, weights_on_gpu_bytes, kv_bytes, work_bytes, reserve_bytes, gpu_total_bytes, free_bytes}" $OUT/fit.json
( while true; do echo "$(date +%s.%N) $(gpu)"; sleep 0.2; done ) > $OUT/smi.txt &
S=$!
$E serve $MODEL:$LEVEL --yes --port $PORT --users $U --context $CTX > $OUT/serve.log 2>&1 &
P=$!
for i in $(seq 1 900); do curl -sf http://127.0.0.1:$PORT/v1/models 2>/dev/null | jq -e ".data[0].id" > /dev/null 2>&1 && break; kill -0 $P 2>/dev/null || break; sleep 1; done
NAME=$(curl -s http://127.0.0.1:$PORT/v1/models | jq -r ".data[0].id"); sleep 3
echo "ready after $i s (alive: $(kill -0 $P 2>/dev/null && echo yes || echo no)); rest: $(info); gpu used $(gpu) MiB"
python3 -I $W/longask.py http://127.0.0.1:$PORT "$NAME" $EACH $U
echo "after $U prompts of $EACH tokens at once: $(info); gpu used $(gpu) MiB"
python3 -I $W/ask.py http://127.0.0.1:$PORT "$NAME" $W/img/bound.png
echo "after the largest picture: $(info); gpu used $(gpu) MiB"
kill $P 2>/dev/null; wait $P 2>/dev/null; kill $S 2>/dev/null
echo "card peak while served: $(sort -k2 -n $OUT/smi.txt | tail -1) MiB of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)"
grep -i "ready in\|plan:\|refus\|error\|out of memory\|sent back" $OUT/serve.log | cut -c1-300 | head -10
echo "== end $(date -u +%FT%TZ)"
