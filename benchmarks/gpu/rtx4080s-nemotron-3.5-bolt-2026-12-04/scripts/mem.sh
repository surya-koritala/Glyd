#!/bin/bash
# A line for each of watch.sh's files: the samples, the least of the host's available memory and of its free swap, the first and the last free swap, the
# process's largest resident size and its high-water mark, the most of the GPU's memory in use (all MiB), the largest load, and the other containers seen.
# usage: mem.sh FILE.mem.tsv...
set -euo pipefail
echo -e "file\tsamples\tmin_host_avail\tmin_swap_free\tswap_free_first\tswap_free_last\tmax_rss\thwm\tmax_gpu\tmax_load1\tothers"
for f in "$@"; do
  awk -F'\t' -v f="$(basename $f .mem.tsv)" 'NR > 1 && $1 !~ /^guard/ { n++; if (a == "" || $2 + 0 < a) a = $2; if (s == "" || $3 + 0 < s) s = $3; if (n == 1) s0 = $3; s1 = $3; if ($4 + 0 > r) r = $4; if ($7 + 0 > h) h = $7;
      if ($8 + 0 > g) g = $8; if ($9 + 0 > l) l = $9; m = split($10, o, " "); for (i = 1; i <= m; i++) seen[o[i]] = 1 }
    /^guard/ { guard = 1 }
    END { names = ""; for (k in seen) names = names (names == "" ? "" : ",") k; printf "%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%s\t%s%s\n", f, n, a, s, s0, s1, r, h, g, l, (names == "" ? "-" : names), (guard ? "\tguard" : "") }' "$f"
done
