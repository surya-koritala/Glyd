#!/usr/bin/env bash
# A job that a pull request can start may go to a self-hosted runner (the owner's PC, the project's AWS runners) only behind the fork guard: its runs-on or
# its if must hold `github.event.pull_request.head.repo.full_name == github.repository`, so that a fork's pull request runs on GitHub's runners or not at
# all. A job is taken to be able to reach a self-hosted runner when its runs-on names `self-hosted` or is chosen by a variable, an input, fromJSON or another
# job's output, or when it calls a reusable workflow with a variable among its inputs. Workflows that no pull request starts are not checked.
# Run by ci.yml's workflow-lint job; by hand: bash .github/scripts/check-runs-on.sh [FILES]
set -euo pipefail
cd "$(dirname "$0")/../.."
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
done
if [ "$fail" = 0 ]; then echo "every self-hosted route a pull request can reach has the fork guard"; fi
exit "$fail"
