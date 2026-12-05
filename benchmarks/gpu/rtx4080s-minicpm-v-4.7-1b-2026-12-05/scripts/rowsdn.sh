#!/bin/bash
# From a layer check run with GLYD_KINDCHECK_ROWS=1: each Gated DeltaNet block's rows held to their own largest magnitude, not the pass's.
# A prompt's pass is judged by its largest row and a decode step is a pass of one row: this prints, a block, the check's two figures, how many of
# the prompt's rows are past the bound of their own magnitude, the largest such, and the largest of the steps' rows.
# usage: rows35.sh KINDCHECK_OUTPUT [BOUND]
set -euo pipefail
F=$1; B=${2:-3e-2}
echo -e "block\tprompt\tsteps\tprompt_rows\tprompt_rows_past_bound_of_own\tlargest_of_own\tat_position\tlargest_step_of_own"
grep -a 'Gated DeltaNet:' "$F" | grep -a 'prompt' | while read -r _ _ l b _; do
  line=$(grep -a "^[a-zA-Z]* *[a-z0-9-]* *$l $b .*Gated DeltaNet" "$F" | head -1)
  p=$(sed -E 's/.*prompt ([0-9.e+-]+), steps ([0-9.e+-]+).*/\1/' <<< "$line"); s=$(sed -E 's/.*steps ([0-9.e+-]+).*/\1/' <<< "$line")
  grep -a "^ *$l $b " "$F" | awk -v blk="$l $b" -v p="$p" -v s="$s" -v bound="$B" '
    /the pass.s scale/ { scale = $NF; rows = $(NF-2); gsub(/[^0-9]/, "", rows); n = rows + 0; next }
    / position / { pos = $4; sub(":", "", pos); d = $5; own = $NF; sub(/\)/, "", own); r = d * scale / own
      if (n > 1) { np++; if (r > bound) past++; if (r > mx) { mx = r; at = pos } } else if (r > ms) ms = r }
    END { printf "%s\t%s\t%s\t%d\t%d\t%.2e\t%s\t%.2e\n", blk, p, s, np, past, mx, at, ms }'
done
