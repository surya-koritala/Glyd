#!/bin/bash
# work.sh MODEL LEVEL OUT [serve args...]: the plan `fit` makes for 4 users on this machine, then `serve` with its users and context; /v1/glyd/info's
# memory at rest, after one request whose prompt is about the planned context, after as many such requests at once as the plan's users, and after two
# images (an ordinary picture, then one at the most pixels the engine takes); nvidia-smi sampled every 200 ms for the card's peak.
# Run under the machine's GPU lock. E: the engine; W: a folder with longask.py, ask.py (../../l4-minicpm-v-tower-room-2026-12-11/scripts) and img/.
set -u
E=${E:?the engine}; W=${W:?the folder of the scripts}; MODEL=$1; LEVEL=$2; OUT=$3; shift 3; PORT=8792
mkdir -p $OUT
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
info() { curl -s http://127.0.0.1:$PORT/v1/glyd/info | jq -c "{n_ctx, total_slots, m: (.memory | {engine_bytes, weights_bytes, kv_bytes, state_bytes, scratch_bytes, peak_bytes})}"; }
echo "== $(date -u +%FT%TZ) $MODEL:$LEVEL $*; gpu used $(gpu) MiB; others $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
$E fit $MODEL:$LEVEL --users 4 --json "$@" > $OUT/fit.json 2> $OUT/fit.err; $E fit $MODEL:$LEVEL --users 4 "$@" > $OUT/fit.txt 2>&1
jq -c "{level, context, users, chunk, weights_on_gpu_bytes, kv_bytes, work_bytes, reserve_bytes, gpu_total_bytes, free_bytes}" $OUT/fit.json
CTX=$(jq .context $OUT/fit.json); U=$(jq .users $OUT/fit.json)
( while true; do echo "$(date +%s.%N) $(gpu)"; sleep 0.2; done ) > $OUT/smi.txt &
S=$!
$E serve $MODEL:$LEVEL --yes --port $PORT --users $U --context $CTX "$@" > $OUT/serve.log 2>&1 &
P=$!
for i in $(seq 1 900); do curl -sf http://127.0.0.1:$PORT/v1/models 2>/dev/null | jq -e ".data[0].id" > /dev/null 2>&1 && break; kill -0 $P 2>/dev/null || break; sleep 1; done
NAME=$(curl -s http://127.0.0.1:$PORT/v1/models | jq -r ".data[0].id"); sleep 3
echo "ready after $i s; rest: $(info); gpu used $(gpu) MiB; mark $(date +%s.%N) rest"
python3 -I $W/longask.py http://127.0.0.1:$PORT "$NAME" $((CTX - 300)) 1
echo "after one prompt of the context: $(info); gpu used $(gpu) MiB; mark $(date +%s.%N) one"
python3 -I $W/longask.py http://127.0.0.1:$PORT "$NAME" $((CTX - 300)) $U
echo "after $U prompts of the context at once: $(info); gpu used $(gpu) MiB; mark $(date +%s.%N) users"
for img in $W/img/ordinary.png $W/img/bound.png; do
  [ -f $img ] || continue
  python3 -I $W/ask.py http://127.0.0.1:$PORT "$NAME" $img
  echo "after $(basename $img): $(info); gpu used $(gpu) MiB; mark $(date +%s.%N) $(basename $img)"
done
kill $P 2>/dev/null; wait $P 2>/dev/null; kill $S 2>/dev/null
echo "card peak while served: $(sort -k2 -n $OUT/smi.txt | tail -1) MiB"
grep -i "ready in\|plan\|refus" $OUT/serve.log | cut -c1-300 | head -8
echo "== end $(date -u +%FT%TZ)"
