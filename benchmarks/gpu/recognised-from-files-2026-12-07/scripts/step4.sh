#!/bin/bash
# A release of a model type no builder takes, recognised from its files: fit, run and serve, and its greedy tokens on given ids, for the comparison with vLLM.
set -u
W=${WORK:?the working folder}
E=$W/target/release/glyd-engine
M=alea-institute/alea-r4-3B-A0.7B-Base
export HF_HOME=$W/hf HOME=$W/home GLYD_NO_UPDATE_CHECK=1
mkdir -p $HOME $W/out
df -h / | tail -1
$E fit $M > $W/out/fit.txt 2>&1; echo FIT-RC=$?
$E run $M --prompt "The capital of France is" --max-tokens 24 > $W/out/run.txt 2>&1; echo RUN-RC=$?
$E serve $M --port 8399 --ctx 4096 > $W/out/serve.log 2>&1 &
pid=$!
for i in $(seq 1 300); do curl -sf localhost:8399/v1/models > /dev/null && break; kill -0 $pid 2> /dev/null || break; sleep 2; done
curl -s localhost:8399/v1/glyd/info > $W/out/info.json
python3 $W/glyd_side.py http://127.0.0.1:8399 $W/out/glyd.json 32 > $W/out/glyd_side.txt 2>&1; echo GLYD-RC=$?
kill $pid; wait $pid 2> /dev/null
echo SERVE-DONE
