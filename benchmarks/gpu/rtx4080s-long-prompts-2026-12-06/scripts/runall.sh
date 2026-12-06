#!/bin/bash
# The record's sessions, one at a time, started from another computer over ssh (HOST): before each one no GPU workflow of the repository is in
# progress or queued (gh, in the checkout the script is run from) and no process holds the card; on the machine, session.sh with CLEAN=1 (the card
# at 320 MiB or less in use, under 6% of the threads busy). Before (bin/glyd-engine.base, main) and after (bin/glyd-engine.new, this change) of a
# configuration run one after the other. A session whose file is there already is not run again.
# usage: HOST=machine W=/the/work/directory/on/it LOCK=/the/lock/file/the/GPU's/users/share/on/it runall.sh OUTDIR
set -uo pipefail
HOST=${HOST:?the machine with the GPU}; W=${W:?its work directory}; LOCK=${LOCK:?its GPU lock file}; OUT=$1
free() {  # up to 40 minutes
  for _ in $(seq 1 120); do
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
    for b in base new; do
      tag=$name-$level-$b-u$u
      ssh $HOST "test -s $W/$OUT/$tag.tsv" && continue
      free || { echo "the card was not free in 40 minutes, before $tag"; exit 1; }
      ssh $HOST "mkdir -p $W/$OUT && W=$W OUTDIR=$OUT CLEAN=1 GPU_LOCK=$LOCK BIN=/w/bin/glyd-engine.$b bash $W/scripts/session.sh $tag glyd $repo:$level $u bench $W/prompts/$name.json --users $u --ctx 8192 --no-draft"
      echo "$tag done $(date -u +%FT%TZ)"
    done
  done
done
