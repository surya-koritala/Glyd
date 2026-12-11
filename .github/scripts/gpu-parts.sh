#!/usr/bin/env bash
# The GPU tests (.github/workflows/gpu-tests.yml) run in parts side by side, each a job of its own (the matrix's `part`), and every step of checks says the
# part it runs in (`if: matrix.part == N`). A step that names a part the matrix does not have would run in none, and its check would be dropped without a
# word: this fails then, and where a part has no step, where the parts cannot be read, or where a step of checks (those after the wait for the GPU) names
# no part. Prints each part's steps.
# Run by ci.yml's Checks job; by hand: bash .github/scripts/gpu-parts.sh [FILE]
set -euo pipefail
cd "$(dirname "$0")/../.."
f=${1:-.github/workflows/gpu-tests.yml}
[ -f "$f" ] || { echo "gpu-parts: $f: no such file"; exit 1; }
awk -v f="$f" '
  # the parts: `- part: N` lines of the matrix (before the steps)
  /^    steps:/ { steps = 1; next }
  !steps && /^          - part: [0-9]+[ ]*$/ { p = $3; parts[p] = 1; order[++np] = p; next }
  # the steps: a name, and its condition where it has one
  function close_step() {
    if (name == "") return
    if (name ~ /^The workspace back/) checks = 0
    if (cond ~ /matrix\.part == [0-9]+/) {
      m = cond; sub(/.*matrix\.part == /, "", m); sub(/[^0-9].*$/, "", m)
      if (!(m in parts)) { printf "%s: the step \"%s\" runs in part %s, which the matrix does not have: it would run in none\n", f, name, m; bad = 1 }
      else { n[m]++; list[m] = list[m] "    " name "\n" }
    } else if (checks) {
      printf "%s: the step \"%s\" comes after the wait for the GPU and names no part (if: matrix.part == N)\n", f, name; bad = 1
    }
    if (name ~ /^Wait for the GPU/) checks = 1
    name = ""; cond = ""
  }
  steps && /^      - (name|uses): / { close_step(); name = $0; sub(/^      - (name|uses): /, "", name); next }
  steps && /^        if: / { cond = $0; next }
  END {
    close_step()
    if (np == 0) { printf "%s: no parts found in its matrix (- part: N)\n", f; exit 1 }
    for (i = 1; i <= np; i++) {
      p = order[i]
      if (!n[p]) { printf "%s: part %s has no step\n", f, p; bad = 1 }
      else printf "part %s: %d steps\n%s", p, n[p], list[p]
    }
    exit bad
  }' "$f"
echo "gpu-parts: every step of the GPU tests runs in a part the matrix has"
