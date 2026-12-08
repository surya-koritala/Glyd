#!/bin/bash
# The engine side (served, greedy on given ids), then vLLM 0.30.0 on the same ids, then the comparison.
set -u
W=${WORK:?the working folder}
E=$W/target/release/glyd-engine
M=alea-institute/alea-r4-3B-A0.7B-Base
export HF_HOME=$W/hf HOME=$W/home GLYD_NO_UPDATE_CHECK=1
$E serve $M --port 8399 --ctx 4096 > $W/out/serve2.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:8399/v1/models > /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep 2; done
python3 $W/glyd_side.py http://127.0.0.1:8399 $W/out/glyd.json 32 > $W/out/glyd_side.txt 2>&1; echo GLYD-RC=$?
cat $W/out/glyd_side.txt
kill $pid; wait $pid 2> /dev/null
$W/step5.sh
