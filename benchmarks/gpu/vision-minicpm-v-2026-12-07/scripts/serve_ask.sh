#!/bin/bash
# One engine served, the record's prompts asked of it, the server stopped: the GPU's memory and the machine's load logged around it.
# usage: serve_ask.sh NAME PORT PROMPTS OUT_DIR NEW ASKER -- SERVER COMMAND...      (run under the GPU lock)
set -u
NAME=$1; PORT=$2; PROMPTS=$3; OUT=$4; NEW=$5; ASK=$6; shift 7
gpu() { nvidia-smi --query-gpu=memory.used --format=csv,noheader | head -1; }
echo "== $NAME $(date -u +%FT%TZ): $*"
echo "gpu at the start: $(gpu); load $(cut -d' ' -f1-3 /proc/loadavg); containers: $(docker ps --format '{{.Image}}' | tr '\n' ' ')"
"$@" > "$OUT/serve-$NAME.log" 2>&1 &
P=$!
# (ready when /v1/models names a model: a server that is still loading answers with an error)
for i in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/v1/models" 2> /dev/null | jq -e '.data[0].id' > /dev/null 2>&1 && break; kill -0 $P 2> /dev/null || break; sleep 1; done
echo "seconds to the first answer of /v1/models: $i; gpu with the model loaded: $(gpu)"
MODEL=$(curl -s "http://127.0.0.1:$PORT/v1/models" | jq -r '.data[0].id')
echo "served as: $MODEL"
"$ASK" "http://127.0.0.1:$PORT" "$MODEL" "$PROMPTS" "$OUT/$NAME" 5 "$NEW" '{"repetition_penalty":1.0}'; echo "client rc=$?"
echo "gpu after the prompts: $(gpu); load $(cut -d' ' -f1-3 /proc/loadavg)"
kill $P 2> /dev/null; wait $P 2> /dev/null
for i in $(seq 1 60); do [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ] && break; sleep 1; done
echo "gpu at the end: $(gpu); containers: $(docker ps --format '{{.Image}}' | tr '\n' ' ')"
echo "== end $(date -u +%FT%TZ)"
