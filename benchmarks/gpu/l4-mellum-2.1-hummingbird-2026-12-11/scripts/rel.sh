#!/bin/bash
# the release checks on the L4 machine: $1 = hb | wren | card ; $2 = model (repo) ; $3 = out dir
set -u
B=$WORK/bin/glyd-engine
export GLYD_CACHE=$WORK/cache
M=$2; OUT=$3; mkdir -p $OUT
serve() { # level port
  local level=$1 port=$2 log=$OUT/serve-$1${S2:+-2}.txt
  local t0=$(date +%s.%N)
  $B serve $M:$level --host-margin 2 --yes --port $port > $log 2>&1 &
  pid=$!
  until curl -sf localhost:$port/v1/models > /dev/null; do
    kill -0 $pid 2>/dev/null || { echo "server exited" >> $log; tail -30 $log; return 1; }
    sleep 2
  done
  echo "ready in $(echo "$(date +%s.%N) - $t0" | bc) s" >> $log
}
ask() { # port name
  local port=$1 n=$2
  curl -s localhost:$port/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer in one word.\"}],\"max_tokens\":400,\"temperature\":0}" > $OUT/$n-chat.json
  curl -s localhost:$port/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Paris right now?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get the current weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"max_tokens\":400,\"temperature\":0}" > $OUT/$n-tool.json
  local t0=$(date +%s.%N)
  curl -s localhost:$port/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about the history of Paris.\"}],\"max_tokens\":512,\"temperature\":0}" > $OUT/$n-long.json
  echo "long reply in $(echo "$(date +%s.%N) - $t0" | bc) s" >> $OUT/serve-$n.txt
}
case $1 in
  hb) serve hummingbird 8601 && ask 8601 hb && $B quality --against http://127.0.0.1:8601 --tasks reasoning,code --n 10 --long 0 --label $M:hummingbird --out $OUT/hb.json > $OUT/quality-hb.txt 2>&1; kill $pid; wait $pid 2>/dev/null ;;
  wren) serve wren 8602 && ask 8602 wren && $B quality --against http://127.0.0.1:8602 --tasks reasoning,code --n 10 --long 0 --label $M:wren --out $OUT/wren.json > $OUT/quality-wren.txt 2>&1; kill $pid; wait $pid 2>/dev/null ;;
  penguin) serve penguin 8604 && ask 8604 penguin && $B quality --against http://127.0.0.1:8604 --tasks reasoning,code --n 10 --long 0 --label $M:penguin --out $OUT/penguin.json > $OUT/quality-penguin.txt 2>&1; kill $pid; wait $pid 2>/dev/null ;;
  hb2) export S2=1; serve hummingbird 8603 && ask 8603 hb2; kill $pid; wait $pid 2>/dev/null ;;
  card) $B quality --card $OUT/wren.json $OUT/hb.json --level hummingbird --out $OUT/card.json > $OUT/card.txt 2>&1 ;;
esac
echo "step $1 done" >> $OUT/steps.txt
