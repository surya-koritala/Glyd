#!/bin/bash
# The table's sessions, one at a time, started from another computer over ssh: before each one no GPU workflow of the repository is in progress or
# queued (gh, in the checkout the script is run from) and no process holds the card; on the machine, the long-prompt record's session.sh
# (benchmarks/gpu/rtx4080s-long-prompts-2026-12-06/scripts, copied to $W/scripts with load.py and summarize.py) with CLEAN=1. Before
# (bin/glyd-engine.base, main) and after (bin/glyd-engine.new, this change) of a configuration run one after the other.
# usage: HOST=machine W=/the/work/directory/on/it LOCK=/the/lock/file/the/GPU's/users/share/on/it table.sh OUTDIR
set -uo pipefail
HOST=${HOST:?the machine with the GPU}; W=${W:?its work directory}; LOCK=${LOCK:?its GPU lock file}; OUT=$1
free() {  # up to 20 minutes
  local a b c
  for _ in $(seq 1 60); do
    a=$(gh run list --workflow GPU --status in_progress --json databaseId -q length); b=$(gh run list --workflow GPU --status queued --json databaseId -q length)
    c=$(ssh $HOST 'nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l')
    [ "$a" = 0 ] && [ "$b" = 0 ] && [ "$c" = 0 ] && return 0
    sleep 20
  done
  return 1
}
for cfg in "swash ibm-granite/granite-swash-3b-a600m penguin" "swash ibm-granite/granite-swash-3b-a600m kestrel" \
           "mellum JetBrains/Mellum2.1-12B-A2.5B-Instruct kestrel" "granite ibm-granite/granite-4.2-3b penguin"; do
  set -- $cfg; name=$1; repo=$2; level=$3
  for u in 1 16; do
    for build in base new; do
      tag=$name-$level-$build-u$u
      free || { echo "the card was not free in 20 minutes, before $tag"; exit 1; }
      ssh $HOST "mkdir -p $W/$OUT && W=$W OUTDIR=$OUT CLEAN=1 GPU_LOCK=$LOCK BIN=/w/bin/glyd-engine.$build bash $W/scripts/session.sh $tag glyd $repo:$level $u bench $W/prompts/$name.json --users $u --ctx 8192 --no-draft"
      echo "$tag done $(date -u +%FT%TZ)"
    done
  done
done
ssh $HOST "python3 $W/scripts/summarize.py $W/$OUT"
