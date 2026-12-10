#!/bin/bash
# decode speed of one user: the server up, a long reply timed (thinking included), twice
cd $WORK
./bin/glyd-engine serve $1 --port 8124 --yes > speed.log 2>&1 &
pid=$!
until curl -sf localhost:8124/v1/models > /dev/null; do kill -0 $pid 2>/dev/null || exit 1; sleep 1; done
for i in 1 2; do
  t0=$(date +%s.%N)
  curl -s localhost:8124/v1/chat/completions -H "content-type: application/json" -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a long story about a lighthouse keeper.\"}],\"max_tokens\":512,\"temperature\":0,\"ignore_eos\":true}" > speed.$i.json
  t1=$(date +%s.%N)
  n=$(python3 -c "import json;print(json.load(open(\"speed.$i.json\"))[\"usage\"][\"completion_tokens\"])")
  echo "request $i: $n tokens in $(echo "$t1 - $t0" | bc) s"
done
kill $pid; wait $pid 2>/dev/null
