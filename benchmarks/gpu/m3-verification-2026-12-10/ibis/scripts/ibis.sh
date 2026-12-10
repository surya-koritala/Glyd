#!/bin/bash
# Ibis's model on the common server, as the folder's scripts run it, in containers of CI's GPU image.
#   ibis.sh pull     tools/download.sh --fast (glyd pull qwen3.8-flash-next:fast) into this directory's Hub cache
#   ibis.sh tests    under the GPU lock: tools/serve.sh --fast (glyd serve qwen3.8-flash-next:fast --context 32768 --users 4 --page ibis/tools --no-think
#                    --temperature 0.5 --min-p 0.1), then tests/test_{server,parallel,concurrent,vision,agents}.py against it; test_flow.js is not run (node)
#   ibis.sh trace    under the GPU lock, two starts of the same server: with GLYD_ACCESS_LOG=1, the agents' long tool loop traced turn by turn
#                    (loop_trace.py: three times at the server's default sampling, as the test asks, and once at temperature 0), test_parallel's four
#                    prompts alone and at once (ibis_parallel.py), test_agents.py --only loop twice; then with GLYD_ENGINE_BATCH_PREFILL=0 as well,
#                    test_parallel.py and ibis_parallel.py again
#   ibis.sh banana   under the GPU lock: test_parallel's banana prompt asked whole (log-probabilities), streamed alone and streamed beside the others
#                    (banana_trace.py)
set -uo pipefail
W=${W:?the work directory on the machine}
. $W/scripts/common.sh
I=/w/src/ibis
U=http://127.0.0.1:$P

# ibis_up TAG [ENV=VALUE...]: tools/serve.sh --fast in a container, the variables given; the seconds to the API answering.
ibis_up() {
  local tag=$1; shift
  local envs=(); for e in "$@"; do envs+=(-e "$e"); done
  docker rm -f rec-serve > /dev/null 2>&1
  local t0=$(date +%s.%N)
  docker run -d --name rec-serve --gpus all --memory=46g --memory-swap=46g --network host --user $(id -u):$(id -g) -v $W:/w -w /w \
    -e HOME=/w/home -e HF_HUB_CACHE=/w/hf -e HF_HUB_OFFLINE=1 -e GLYD_BIN=/w/target/release/glyd "${envs[@]}" $IMG bash $I/tools/serve.sh --fast $P > /dev/null
  local ok=0
  for i in $(seq 1 900); do
    curl -sf localhost:$P/v1/models > /dev/null 2>&1 && { ok=1; break; }
    docker inspect -f '{{.State.Running}}' rec-serve 2> /dev/null | grep -q true || break
    sleep 1
  done
  echo "serve ibis-fast $tag ($*): up=$ok after $(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) s"
  IBIS_TAG=$tag
  [ $ok = 1 ]
}

ibis_down() {
  docker logs rec-serve > $OUT/serve-ibis-$IBIS_TAG.log 2>&1
  docker rm -f rec-serve > /dev/null 2>&1
  grep -v '%' $OUT/serve-ibis-$IBIS_TAG.log | grep -E "glyd:|Plan:|Mode:|Ready in|load\]|users at once|panic|error" | head -n 20
}

# run_test NAME [ARGS...]: tests/test_NAME.py against the server, its lines in $OUT/ibis-test_NAME$TAG.txt.
run_test() {
  local t=$1; shift
  echo "== tests/test_$t.py $* $(date -u +%T)"
  local s0=$(date +%s)
  python3 -I $W/src/ibis/tests/test_$t.py --url $U "$@" 2>&1 | tee $OUT/ibis-test_$t${TAG:-}.txt | tail -n 40
  echo "(test_$t: $(( $(date +%s) - s0 )) s)"
}

case $1 in
  pull)
    echo "start $(date -u +%FT%TZ); $(df -h / | tail -1)"
    docker run --rm --name rec-pull --user $(id -u):$(id -g) -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hf -e GLYD_BIN=/w/target/release/glyd $IMG \
      bash $I/tools/download.sh --fast 2>&1 | grep -v '%' | tail -n 20
    echo "end $(date -u +%FT%TZ); $(df -h / | tail -1)"; du -sh $W/hf ;;
  tests)
    go() {
      ibis_up tests && {
        card; ram
        curl -s localhost:$P/v1/glyd/info > $OUT/info-ibis.json
        for t in server parallel concurrent vision agents; do run_test $t; done
        card; ram
      }
      ibis_down
    }
    locked go ;;
  trace)
    go() {
      ibis_up trace GLYD_ACCESS_LOG=1 && {
        for k in 1 2 3; do python3 -I $W/scripts/loop_trace.py $U $OUT loop-default-$k none; done
        python3 -I $W/scripts/loop_trace.py $U $OUT loop-greedy 0
        python3 -I $W/scripts/ibis_parallel.py $U $OUT parallel-prefill
        TAG=-loop-1 run_test agents --only loop; TAG=-loop-2 run_test agents --only loop
      }
      ibis_down
      ibis_up noprefill GLYD_ACCESS_LOG=1 GLYD_ENGINE_BATCH_PREFILL=0 && {
        TAG=-noprefill run_test parallel
        python3 -I $W/scripts/ibis_parallel.py $U $OUT parallel-noprefill
      }
      ibis_down
    }
    locked go ;;
  banana)
    go() {
      ibis_up banana && python3 -I $W/scripts/banana_trace.py $U $OUT
      ibis_down
    }
    locked go ;;
esac
