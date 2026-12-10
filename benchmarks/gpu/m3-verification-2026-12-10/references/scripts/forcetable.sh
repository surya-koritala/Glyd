#!/bin/bash
# The forced one-token runs side by side: for each place K of c-long, each run's three likeliest tokens with their log-probabilities.
# usage: forcetable.sh OUT_DIR RUN...
set -euo pipefail
D=$1; shift
for r in "$@"; do
  jq -r --arg r "$r" '"\(.id)\t\($r)\t" + ([.top[0][0:3][] | "\(.[0]) \(.[1]*1000|round/1000)"] | join("  "))' $D/$r.gen.jsonl
done | sort -t@ -k2,2n -s
