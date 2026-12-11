#!/bin/bash
# measure.sh ENGINE MODEL LEVEL OUT PORT IMAGES...: the plan `fit` makes for MODEL:LEVEL on this machine, then `serve MODEL:LEVEL` with its plan; the GPU
# memory at rest (/v1/glyd/info's memory, nvidia-smi), then each image asked in turn (scripts/ask.py) and the memory read after it: `peak_bytes` is the
# most the engine has held since it started, so the images go from the fewest patches to the most. Run under the GPU lock (gpu-run).
set -u
E=$1; MODEL=$2; LEVEL=$3; OUT=$4; PORT=$5; shift 5
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
gpu() { nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader | head -1; }
info() { curl -s "http://127.0.0.1:$PORT/v1/glyd/info" | jq -c '{n_ctx, total_slots, memory}'; }
echo "== $(date -u +%FT%TZ) $MODEL:$LEVEL; engine $($E --version 2>&1 | head -1)"
echo "gpu at the start: $(gpu); load $(cut -d' ' -f1-3 /proc/loadavg); other processes on the card: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
"$E" fit "$MODEL:$LEVEL" --json > "$OUT/fit.json" 2> "$OUT/fit.err"; echo "fit --json rc=$?"
"$E" fit "$MODEL:$LEVEL" > "$OUT/fit.txt" 2>&1; echo "fit rc=$?"
"$E" serve "$MODEL:$LEVEL" --yes --port "$PORT" > "$OUT/serve.log" 2>&1 &
P=$!
for i in $(seq 1 900); do curl -sf "http://127.0.0.1:$PORT/v1/models" 2> /dev/null | jq -e '.data[0].id' > /dev/null 2>&1 && break; kill -0 $P 2> /dev/null || break; sleep 1; done
NAME=$(curl -s "http://127.0.0.1:$PORT/v1/models" | jq -r '.data[0].id')
echo "ready after ${i} s as $NAME; gpu: $(gpu)"
sleep 3
echo "at rest: $(info)"
echo "gpu at rest: $(gpu)"
for img in "$@"; do
  python3 -I "$HERE/ask.py" "http://127.0.0.1:$PORT" "$NAME" "$img"
  echo "after $(basename "$img"): $(info)"
  echo "gpu after $(basename "$img"): $(gpu)"
done
kill $P 2> /dev/null; wait $P 2> /dev/null
for i in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 500 ] && break; sleep 1; done
echo "gpu at the end: $(gpu)"
echo "== end $(date -u +%FT%TZ)"
