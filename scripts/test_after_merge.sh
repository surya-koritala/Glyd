#!/usr/bin/env bash
# The engine's integration tests that run after the merge: the lines of glyd-engine/tests/after-merge-programs.txt, a program of tests and one test of it each. Each runs once and
# passes; a name that is no test there fails. THREADS: how many at once (4). Arguments go to cargo test (the target dir is CARGO_TARGET_DIR's).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
list=$(grep -v '^#' glyd-engine/tests/after-merge-programs.txt | grep .) || { echo "glyd-engine/tests/after-merge-programs.txt names no test"; exit 1; }
log=$(mktemp); trap 'rm -f "$log"' EXIT
rc=0
for program in $(awk '{ print $1 }' <<< "$list" | sort -u); do
  names=$(awk -v p="$program" '$1 == p { print $2 }' <<< "$list")
  # shellcheck disable=SC2086
  cargo test --profile ci -p glyd-engine --test "$program" "$@" -- --test-threads="${THREADS:-4}" --exact $names 2>&1 | tee "$log" || rc=1
  for t in $names; do grep -qE "^test $t \.\.\. ok$" "$log" || { echo "$program: $t did not run and pass"; rc=1; }; done
done
exit $rc
