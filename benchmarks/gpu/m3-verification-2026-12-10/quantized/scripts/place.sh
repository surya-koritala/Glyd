#!/bin/bash
# The likeliest tokens and their log-probabilities at one place of one prompt, in each run given (ask.sh's OUT.gen.jsonl): to read a large
# difference where it is.
# usage: place.sh PROMPT PLACE RUN...
set -euo pipefail
P=$1; I=$2; shift 2
for r in "$@"; do
  printf '%-22s ' "$(basename $r)"; jq -rc --arg p "$P" --argjson i "$I" 'select(.id == $p) | .top[$i] | map("\(.[0]):\(.[1]*1000|round/1000)") | join("  ")' "$r.gen.jsonl"
done
