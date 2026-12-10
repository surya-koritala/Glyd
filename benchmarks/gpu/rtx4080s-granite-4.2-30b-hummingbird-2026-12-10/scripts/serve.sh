#!/bin/bash
# serve granite at hummingbird, time to ready, a chat and a tool call, then stop. $1: log name
cd $WORK
log=$1; t0=$(date +%s.%N)
./bin/glyd-engine serve $2 --port 8123 --yes > $log 2>&1 &
pid=$!
until curl -sf localhost:8123/v1/models > /dev/null; do
  kill -0 $pid 2>/dev/null || { echo "server exited"; tail -20 $log; exit 1; }
  sleep 1
done
t1=$(date +%s.%N); echo "ready in $(echo "$t1 - $t0" | bc) s" | tee -a $log.times
curl -s localhost:8123/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"granite\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France? Answer in one word.\"}],\"max_tokens\":400,\"temperature\":0}" > $log.chat.json
curl -s localhost:8123/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"granite\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Paris right now?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get the current weather for a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"max_tokens\":400,\"temperature\":0}" > $log.tool.json
curl -s localhost:8123/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"granite\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a short paragraph about the history of Paris.\"}],\"max_tokens\":700,\"temperature\":0}" > $log.long.json
kill $pid; wait $pid 2>/dev/null
echo done
