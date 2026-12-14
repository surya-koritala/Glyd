#!/usr/bin/env bash
# A job that a pull request can start may go to a self-hosted runner (the owner's PC, the project's AWS runners) only behind the fork guard: its runs-on or
# its if must hold `github.event.pull_request.head.repo.full_name == github.repository`, so that a fork's pull request runs on GitHub's runners or not at
# all. A job is taken to be able to reach a self-hosted runner when its runs-on names `self-hosted` or is chosen by a variable, an input, fromJSON or another
# job's output, or when it calls a reusable workflow with a variable among its inputs. Workflows that no pull request starts are not checked.
# Also, in the same workflows: no secret where code of the checked-out tree runs (on a pull request the tree is the pull request's): a step with a
# `secrets.` value in its env or with fails when it runs a file of the tree (a script, ./x, .github/ or scripts/, cargo, make, npm, node, python) or is a
# local action (uses: ./...), or when a step before it in its job did (that step could change what the later one runs: PATH, GITHUB_ENV, the files).
# Run by ci.yml's workflow-lint job; by hand: bash .github/scripts/check-runs-on.sh [FILES]; bash .github/scripts/check-runs-on.sh --selftest
set -euo pipefail
cd "$(dirname "$0")/../.."
if [ "${1:-}" = --selftest ]; then
  t=$(mktemp -d); trap 'rm -rf "$t"' EXIT
  head='on:\n  pull_request:\njobs:\n  a:\n    runs-on: ubuntu-latest\n    steps:\n'
  printf "$head"'      - name: list\n        env:\n          T: ${{ secrets.X }}\n        run: curl -o r.json https://example.invalid\n      - uses: actions/checkout@v4\n      - run: bash .github/scripts/route.sh decide\n' > "$t/good.yml"
  printf "$head"'      - uses: actions/checkout@v4\n      - name: route\n        env:\n          T: ${{ secrets.X }}\n        run: bash .github/scripts/route.sh decide\n' > "$t/script.yml"
  printf "$head"'      - uses: actions/checkout@v4\n      - run: |\n          echo hi\n          cargo xtask x\n      - env:\n          T: ${{ secrets.X }}\n        run: curl https://example.invalid\n' > "$t/after.yml"
  printf "$head"'      - uses: actions/checkout@v4\n      - uses: ./.github/actions/sign\n        with:\n          key: ${{ secrets.X }}\n' > "$t/local.yml"
  sed 's/  pull_request:/  push:/' "$t/script.yml" > "$t/nopr.yml"
  rc=0
  bash "$0" "$t/good.yml" > /dev/null || { echo "selftest: a secret step that runs only curl, before the checkout, was refused"; rc=1; }
  bash "$0" "$t/nopr.yml" > /dev/null || { echo "selftest: a workflow no pull request starts was checked"; rc=1; }
  for c in script after local; do bash "$0" "$t/$c.yml" > /dev/null 2>&1 && { echo "selftest: $c.yml (a secret beside the tree's code) passed"; rc=1; }; done
  [ "$rc" = 0 ] && echo "check-runs-on: selftest passed (a secret beside the tree's code is refused, a clean step is not)"
  exit "$rc"
fi
guard='github.event.pull_request.head.repo.full_name == github.repository'
fail=0
if [ $# -eq 0 ]; then set -- .github/workflows/*.yml; fi
for f in "$@"; do
  # (a trigger a pull request starts: pull_request or pull_request_target, under `on:` or in its one-line form)
  if ! awk '/^on:/ { on = 1; if ($0 ~ /pull_request/) hit = 1; next }
            on && /^[^ #]/ { exit }
            on && /^  pull_request(_target)?:/ { hit = 1 }
            END { exit !hit }' "$f"; then
    continue
  fi
  awk -v f="$f" -v g="$guard" '
    function check() {
      if (job == "") return
      capable = (runs ~ /self-hosted|vars[.[]|inputs\.|fromJSON|needs\./) || (uses ~ /^\.\// && with ~ /vars[.[]/)
      if (capable && index(runs, g) == 0 && index(cond, g) == 0) {
        printf "%s: job %s can reach a self-hosted runner from a fork'"'"'s pull request: %s\n", f, job, (runs != "" ? runs : "uses " uses); bad = 1
      }
    }
    /^jobs:/ { injobs = 1; next }
    !injobs { next }
    /^  [A-Za-z0-9_-]+:[ ]*$/ { check(); job = $1; sub(/:$/, "", job); runs = ""; cond = ""; uses = ""; with = ""; mode = ""; next }
    /^    runs-on:/ { runs = $0; mode = ""; next }
    /^    if:/ { cond = $0; mode = "if"; next }
    /^    uses:/ { uses = $2; mode = ""; next }
    /^    with:/ { mode = "with"; next }
    /^    [A-Za-z_-]+:/ { mode = ""; next }
    mode == "if" && /^      / { cond = cond " " $0; next }
    mode == "with" && /^      / { with = with " " $0; next }
    END { check(); exit bad }' "$f" || fail=1
  # (no secret where the tree's code runs: per job, the steps in order)
  awk -v f="$f" '
    function tree(x) { return x ~ /(\.sh|\.py|\.mjs)([^A-Za-z0-9_]|$)|(^|[^A-Za-z0-9_.])\.\/|\.github\/|(^|[^A-Za-z0-9_])scripts\/|(^|[^A-Za-z0-9_-])(cargo|make|npm|npx|node|python3?|pip3?) / }
    function step() {
      if (sname == "") return
      if (secret && (ran || code)) { printf "%s: job %s, step %s: a secret where code of the checked-out tree runs%s\n", f, job, sname, (code ? "" : " (a step before it ran the tree'"'"'s code)"); bad = 1 }
      if (code) ran = 1
      sname = ""; secret = 0; code = 0
    }
    /^jobs:/ { injobs = 1; next }
    !injobs { next }
    /^  [A-Za-z0-9_-]+:[ ]*$/ { step(); job = $1; sub(/:$/, "", job); ran = 0; next }
    /^      - / { step(); sname = $0; sub(/^      - /, "", sname); n++; sname = sname " (#" n ")"; mode = ""
                  line = $0; sub(/^      - /, "        ", line); $0 = line }
    sname != "" && /^        uses: *\.\// { code = 1 }
    sname != "" && /^        run:/ { mode = "run"; if (tree($0)) code = 1; next }
    sname != "" && /^        (env|with):/ { mode = "sec"; if ($0 ~ /secrets\./) secret = 1; next }
    sname != "" && /^        [A-Za-z_-]+:/ { mode = ""; if ($0 ~ /^        (env|with):.*secrets\./) secret = 1; next }
    sname != "" && /^          / { if (mode == "run" && tree($0)) code = 1; if (mode == "sec" && $0 ~ /secrets\./) secret = 1; next }
    END { step(); exit bad }' "$f" || fail=1
done
if [ "$fail" = 0 ]; then echo "every self-hosted route a pull request can reach has the fork guard, and no secret is where the tree's code runs"; fi
exit "$fail"
