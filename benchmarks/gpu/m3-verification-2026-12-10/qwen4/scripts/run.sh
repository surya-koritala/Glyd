#!/bin/bash
# The runs of this record on the 16 GB card. `run.sh STEP [STEP...]`: the steps in order under one take of the GPU lock (common.sh `locked`: the card
# free of CI's GPU job first), each step one word with its arguments joined by commas:
#   fit                  glyd fit of the release: the levels, at 4 users of 8,192 tokens, the CPU plan (--device cpu), and fit --json
#   images               kestrel (the default context and users): the capital, then images.py's pictures through both routes, the card's memory after each
#   saved,LEVEL          two starts at LEVEL (the default context and users): the first packs and saves the routed experts, the second reads them; the capital each
#   ask,LEVEL            LEVEL at one user of 8,192 tokens: ask.py's requests (the 2026-12-08 record's)
#   users4,LEVEL         LEVEL at 4 users of 8,192 tokens: users4.py (each request alone, then the four at once)
#   users4b,LEVEL        the same with GLYD_ENGINE_BATCH_PREFILL=0 (each prompt read in a pass of its own)
#   exact,LEVEL          LEVEL served with --exact-replies
#   mode,TAG,MODE,LIMIT[,LEVEL]  --load-mode MODE at LEVEL (default wren), --context 4096 --users 1, the container's lock limit LIMIT (bytes, -1 none, "default"
#                        the container's): the start's lines, /v1/glyd/info's load, the process's VmLck and the release's mappings' resident and locked bytes,
#                        a reply, the same after it
#   rm                   the saved copies of the release's experts deleted from the engine's cache
set -uo pipefail
W=${W:?the work directory on the machine}
. $W/scripts/common.sh

# The release's files mapped by the server (PID 1 of its container): resident and locked kB, summed over the mappings of each kind of file.
maps() {
  docker exec rec-serve bash -c 'awk "/^[0-9a-f]+-[0-9a-f]+ / {f = (\$6 ~ /\\.safetensors\$/) ? \"release\" : (\$6 ~ /\\/\\.cache\\/glyd\\//) ? \"saved\" : \"other\"} /^Rss:/ {r[f] += \$2} /^Locked:/ {l[f] += \$2} END {for (k in r) printf \"%s mappings: resident %d kB, locked %d kB; \", k, r[k], l[k]; print \"\"}" /proc/1/smaps'
}

st_fit() {
  docker run --rm --gpus all --user $(id -u):$(id -g) -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hf -e HF_HUB_OFFLINE=1 $IMG bash -c "
    /w/target/release/glyd fit $M 2>&1 | grep -v '^\$'; echo '-- at 4 users of 8192:'; /w/target/release/glyd fit $M --users 4 --context 8192 2>&1 | head -8
    echo '-- --device cpu:'; /w/target/release/glyd fit $M --device cpu 2>&1 | grep -v '^\$'
    /w/target/release/glyd fit $M --json > /w/out/fit.json 2>&1; /w/target/release/glyd fit $M:wren --json > /w/out/fit-wren.json 2>&1; true" 2>&1 | grep -v -E '^(==========|== CUDA ==|$)|NVIDIA|license|Copyright|governed|NGC|convenience|tr: misaligned'
}

st_images() {
  serve_up k-img kestrel && {
    card; ram; proc_mem
    curl -s localhost:$P/v1/glyd/info > $OUT/info-k-img.json
    capital
    python3 -I $W/scripts/images.py $P $OUT $W/src
    curl -s localhost:$P/v1/glyd/info > $OUT/info-k-img-after.json
    card; ram
  }
  serve_down
}

st_saved() {
  local L=$1
  for n in 1 2; do
    serve_up $L-$n $L && { card; ram; capital; }
    serve_down
    du -sh $W/home/.cache/glyd/engine/* 2> /dev/null
  done
}

st_ask() {
  local L=$1
  serve_up $L-ask $L --users 1 --context 8192 && {
    card; ram
    curl -s localhost:$P/v1/glyd/info > $OUT/info-$L-ask.json
    mkdir -p $OUT/replies; python3 -I $W/scripts/ask.py $P $OUT/replies $L
    card
  }
  serve_down
}

st_users4() {
  local L=$1
  serve_up $L-users4 $L --users 4 --context 8192 && {
    card; ram
    python3 -I $W/scripts/users4.py $P $OUT $L
    card
  }
  serve_down
}

# users4.py again with the prompts of a pass not read together (GLYD_ENGINE_BATCH_PREFILL=0: each prompt its own pass), as docs/serve-api.md names it.
st_users4b() {
  local L=$1
  export EXTRA="-e GLYD_ENGINE_BATCH_PREFILL=0"
  serve_up $L-users4-noprefill $L --users 4 --context 8192 && {
    card; ram
    python3 -I $W/scripts/users4.py $P $OUT $L-noprefill
  }
  EXTRA=
  serve_down
}

# --exact-replies asked of the release (a family the mode does not hold is refused at the start, docs/config.md).
st_exact() {
  local L=$1
  MOST=300 serve_up $L-exact $L --users 4 --context 8192 --exact-replies && capital
  serve_down
}

st_mode() {
  local tag=$1 mode=$2 lim=$3 L=${4:-wren}
  case $lim in default) EXTRA= ;; *) EXTRA="--ulimit memlock=$lim:$lim" ;; esac
  export EXTRA
  serve_up $tag $L --load-mode $mode --context 4096 --users 1 && {
    echo "lock limit in the container (ulimit -l, KiB): $(docker exec rec-serve bash -c 'ulimit -l')"
    card; ram
    curl -s localhost:$P/v1/glyd/info | python3 -c 'import json,sys; v=json.load(sys.stdin); print("info load:", json.dumps(v.get("load")))'
    proc_mem; maps
    local q0=$(date +%s.%N)
    curl -s localhost:$P/v1/chat/completions -H 'content-type: application/json' \
      -d '{"messages":[{"role":"user","content":"Name three rivers of Europe."}],"max_tokens":48,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}' \
      | python3 -c 'import json,sys; v=json.load(sys.stdin); print("reply:", repr(v["choices"][0]["message"]["content"][:120]), v.get("usage"))'
    echo "reply in $(echo "$(date +%s.%N) - $q0" | bc | cut -c1-5) s"
    proc_mem; maps; ram
  }
  EXTRA=
  serve_down
}

st_rm() {
  # (one level's copy is there at a time in this record's order: kestrel's, then linnet's, then wren's)
  for x in $(ls -d $W/home/.cache/glyd/engine/Qwen--Qwen4-35B-A3B-* 2> /dev/null); do echo "deleting $x ($(du -sh $x | cut -f1))"; rm -rf $x; done
  df -h / | tail -1
}

steps() {
  for s in "$@"; do
    echo; echo "=== $s $(date -u +%T)"
    IFS=, read -r name a b c d <<< "$s"
    st_$name $a $b $c $d
  done
}
locked steps "$@"
