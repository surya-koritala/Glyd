#!/bin/bash
# four.sh ENGINE MODEL LEVEL : fit, run, serve and four.py on one checkpoint
mkdir -p f4; export HF_HUB_OFFLINE=1 DO_NOT_TRACK=1; E=$1 M=$2 n=$(basename $2) T=$2${3:+:$3}
$E fit $T > f4/$n-fit.txt 2>&1; echo "== $n fit rc $?"; grep -E "^Plan|level,|does not fit|^glyd" f4/$n-fit.txt | head -4 | cut -c1-260
printf 'What is 17 plus 25? Answer with the number only.\nNow add 8 to it. The number only.\n/bye\n' | timeout 600 $E run $T --yes > f4/$n-run.txt 2>&1; echo "run rc $?"; tail -12 f4/$n-run.txt | cut -c1-300
$E serve $T --port 8000 --context 16384 --users 4 --yes > f4/$n-serve.txt 2>&1 & p=$!
for i in $(seq 1 300); do curl -sf -m 3 http://127.0.0.1:8000/v1/models > /dev/null && break; kill -0 $p 2>/dev/null || { echo "did not start"; tail -4 f4/$n-serve.txt; exit 1; }; sleep 2; done
grep -i "ready in" f4/$n-serve.txt | cut -c1-200; python3 -I four.py $n f4/$n.json docs/serve-api.md; kill -TERM $p; wait $p; echo "serve rc $?"
