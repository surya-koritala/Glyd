#!/bin/bash
# q.sh SPEC LABEL OUT [N]: the engine serves SPEC (MODEL:LEVEL or a directory) on the L4, then `quality --against` it (the release records'
# method: 192 prefixes, N reasoning and N code tasks, no long task), the server stopped. $WORK holds the engine, $FAST the engine's cache.
set -u
B=$WORK/bin/glyd-engine
export GLYD_CACHE=$FAST/cache
M=$1; L=$2; OUT=$3; N=${4:-10}
mkdir -p $OUT
port=$((8700 + RANDOM % 200))
log=$OUT/serve-$L.txt
t0=$(date +%s)
$B serve $M --host-margin 2 --yes --port $port > $log 2>&1 &
pid=$!
until curl -sf localhost:$port/v1/models > /dev/null; do
  kill -0 $pid 2>/dev/null || { echo "server exited" >> $log; tail -20 $log; exit 1; }
  sleep 2
done
echo "ready in $(( $(date +%s) - t0 )) s" >> $log
nvidia-smi --query-gpu=memory.used --format=csv,noheader >> $log
t1=$(date +%s)
$B quality --against http://127.0.0.1:$port --tasks reasoning,code --n $N --long 0 --label $L --out $OUT/$L.json > $OUT/quality-$L.txt 2>&1
echo "quality in $(( $(date +%s) - t1 )) s" >> $log
kill $pid; wait $pid 2>/dev/null
exit 0
