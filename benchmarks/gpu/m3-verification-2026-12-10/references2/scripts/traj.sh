#!/bin/bash
# Alpamayo 2 Edge's trajectory tokens (ids FROM to TO-1: the release's traj_ids, history_id0 131072 with traj_vocab_size 4000) in a run's replies:
# per prompt, how many of the made tokens are one, and the made tokens' first ids.
# usage: traj.sh RUN.gen.jsonl [FROM] [TO]
set -euo pipefail
F=${2:-131072}; T=${3:-135072}
jq -rn --argjson f $F --argjson t $T --slurpfile g "$1" '
  def tr: . >= $f and . < $t;
  ($g[] | "\(.id): \([.ids[] | select(tr)] | length) of \(.ids | length) made tokens are trajectory tokens; the first: \(.ids[0:6] | map(tostring) | join(","))"),
  "in all: \([$g[] | .ids[] | select(tr)] | length) of \([$g[] | .ids | length] | add)"'
