#!/bin/bash
# OpenCode's own tests and ours, run on the source as build.sh has patched it.
#
#   code/tests.sh [PACKAGE...]      tui, cli, core, server, util and client where none is named
#
# The tests patch says what the screens' and the commands' tests expect of Glyd Code. A test that fails otherwise has to be named in tests-differ.txt, with
# what it holds that Glyd Code does not do; one that is not there stops this. Run it after code/build.sh, in the same GLYD_CODE_WORK.
# GLYD_CODE_TEST_SECONDS: the time each test has, 30 where it is not set, as OpenCode's own scripts give its screens and commands (Bun's own 5 is too little on a busy machine).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=${GLYD_CODE_WORK:-$(dirname "$here")/target/glyd-code}
bun=${BUN_PROGRAM:-bun}
PATH=$(dirname "$(command -v "$bun")"):$PATH
export CI=1
# (what glyd code says of Glyd's own files, which the tools ask about: here there are none; where nothing is said, every change is asked about)
export GLYD_CODE_ASKS="[]"
[ $# -gt 0 ] || set -- tui cli core server util client
bad=0
for package in "$@"; do
  log=$work/tests-$package.txt
  (cd "$work/src/packages/$package" && "$bun" test --timeout $((${GLYD_CODE_TEST_SECONDS:-30} * 1000))) > "$log" 2>&1 || true
  counts=$(sed $'s/\x1b\\[[0-9;]*m//g' "$log" | grep -E '^ *[0-9]+ (pass|fail|skip|error)' | tr -s ' \n' ' ' || true)
  [ -n "$counts" ] || { echo "tests: $package did not run to its end: $log" >&2; exit 1; }
  # (a name with a path or a number of its own in it is one line all the same: the time it took is cut off)
  fresh=$(sed $'s/\x1b\\[[0-9;]*m//g' "$log" | sed -n 's/^(fail) \(.*\)$/\1/p' | sed -E 's/ \[[0-9.]+m?s\]$//' | sort -u |
    grep -vxF -f <(sed -n "s/^$package	//p" "$here/tests-differ.txt") || true)
  echo "tests: $package:$counts"
  if [ -n "$fresh" ]; then
    bad=1
    echo "tests: $package: these fail and are not in code/tests-differ.txt:" >&2
    echo "$fresh" | sed 's/^/  /' >&2
  fi
done
exit $bad
