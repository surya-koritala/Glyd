# Sourced by the run scripts. W: the work directory on the machine (the clone in $W/src, the build in $W/target, the release in $W/hf, the engine's cache
# under $W/home/.cache/glyd). Every server runs in a container of CI's GPU image as the machine's user, held to 46 GiB of memory, the GPU lock taken by the caller.
W=${W:?the work directory on the machine}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
M=${M:-Qwen/Qwen4-35B-A3B}
P=${P:-8142}
LOCK=${LOCK:?the GPU lock file of the machine}
OUT=${OUT:-$W/out}; mkdir -p $OUT

# Whether the card is free of others: no other container given the GPU (CI's GPU job, which itself waits up to 30 minutes for a GPU another program
# holds) and no other process on the card but CI's CPU test binaries (actions-runners/*/target/ci/deps/), which open a context of about 250 MiB for a
# minute or two and are let be.
card_others() {
  local ci=$(for c in $(docker ps -q); do docker inspect -f '{{.Name}} {{.HostConfig.DeviceRequests}}' $c; done | grep -v '^/rec-' | grep -c 'gpu')
  local apps=$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -c .)
  local tests=$(nvidia-smi --query-compute-apps=pid,name --format=csv,noheader | grep -c 'actions-runners/[a-z0-9-]*/_work/Glyd/Glyd/target/ci/deps/')
  [ "$ci" = 0 ] && [ "$apps" = "$tests" ]
}

# Waits at most $1 seconds for card_others, looking every 2 seconds (CI's GPU jobs come one after another, a few seconds apart).
card_free() {
  local most=${1:-1800} t0=$(date +%s)
  while :; do
    card_others && return 0
    [ $(( $(date +%s) - t0 )) -ge $most ] && { echo "the card is not free after $most s:"; for c in $(docker ps -q); do docker inspect -f '{{.Name}} {{.HostConfig.DeviceRequests}}' $c; done | grep gpu; nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader; return 1; }
    sleep 2
  done
}

card() { echo "card: $(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader); processes: $(nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv,noheader | tr '\n' ';')"; }
ram() { echo "ram (GiB): $(free -g | awk '/^Mem:/ {print "total " $2 ", used " $3 ", free " $4 ", cache " $6 ", available " $7}')"; }

# serve_up TAG LEVEL [ARGS...]: `glyd serve $M:LEVEL --yes --port $P ARGS` in a container (EXTRA: more `docker run` options); the seconds from the command to
# the API answering; the server's lines in $OUT/serve-TAG.log once it stops (serve_down). Returns 1 where it did not come up in $MOST seconds (default 1200).
serve_up() {
  local tag=$1 level=$2; shift 2
  docker rm -f rec-serve > /dev/null 2>&1
  local t0=$(date +%s.%N)
  docker run -d --name rec-serve --gpus all --memory=${MEM:-46g} --memory-swap=${MEM:-46g} --network host --user $(id -u):$(id -g) ${EXTRA:-} -v $W:/w -w /w \
    -e HOME=/w/home -e HF_HUB_CACHE=/w/hf -e HF_HUB_OFFLINE=1 $IMG /w/target/release/glyd serve $M${level:+:$level} --yes --port $P "$@" > /dev/null
  local ok=0
  for i in $(seq 1 ${MOST:-1200}); do
    curl -sf localhost:$P/v1/models > /dev/null 2>&1 && { ok=1; break; }
    docker inspect -f '{{.State.Running}}' rec-serve 2> /dev/null | grep -q true || break
    sleep 1
  done
  echo "serve $tag ($M${level:+:$level} $*): up=$ok after $(echo "$(date +%s.%N) - $t0" | bc | cut -c1-6) s"
  SERVE_TAG=$tag
  [ $ok = 1 ]
}

serve_down() {
  docker logs rec-serve > $OUT/serve-$SERVE_TAG.log 2>&1
  docker rm -f rec-serve > /dev/null 2>&1
  grep -v '%' $OUT/serve-$SERVE_TAG.log | grep -iE "ready in|plan:|packing|packed|loaded|read from|level|load mode|warning|lock|refus|error|panic|tower|image|places" | head -30
}

# The server's own figures (PID 1 of its container): /proc status lines and its smaps' totals.
proc_mem() {
  docker exec rec-serve bash -c 'grep -E "VmLck|VmPin|VmRSS|RssAnon|RssFile|RssShmem|VmHWM" /proc/1/status | tr -s " \t" " " | tr "\n" " "; echo; awk "/^Locked:/ {l += \$2} END {print \"smaps Locked total: \" l + 0 \" kB\"}" /proc/1/smaps'
}

# The answer to the capital question (greedy, thinking off) and its time.
capital() {
  local q0=$(date +%s.%N)
  curl -s localhost:$P/v1/chat/completions -H 'content-type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}],"max_tokens":16,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' > $OUT/reply-$SERVE_TAG.json
  echo "reply in $(echo "$(date +%s.%N) - $q0" | bc | cut -c1-5) s: $(grep -o '"content":"[^"]*"' $OUT/reply-$SERVE_TAG.json | head -1)"
}

# Waits (at most WAIT seconds, default 2 hours) for the card to be free, then takes the GPU lock (waiting at most 30 minutes) and, where the card is still
# free, runs "$@" with it held; else gives the lock back and waits again. The lock is given back when "$@" returns.
locked() {
  local t0=$(date +%s) most=${WAIT:-7200} rc=3
  while [ $rc = 3 ]; do
    local left=$(( most - ($(date +%s) - t0) ))
    [ $left -gt 0 ] && card_free $left || { echo "no free card in $most s"; return 1; }
    (
      flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
      card_others || exit 3
      echo "== lock taken $(date -u +%FT%TZ)"
      card; ram
      "$@"
      echo "== lock given back $(date -u +%FT%TZ)"
    ) 9> $LOCK
    rc=$?
  done
  return $rc
}
