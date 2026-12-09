#!/usr/bin/env bash
# One workflow for pull requests, pushes and timers: a pull request, a merge-queue entry or a push to a branch starts one run, of ci.yml (named CI), and
# nothing else. Fails when any other workflow file starts on pull_request, pull_request_target, merge_group, workflow_run or a push to a branch (a push of
# tags alone is a release's, and may), and when ci.yml is not named CI. Starlings' two workflows are another project's and are not read.
# Run by ci.yml's Checks job (with the fork guard's lint); by hand: bash .github/scripts/check-one-ci.sh [FILES]
set -euo pipefail
cd "$(dirname "$0")/../.."
# (the release chain's one link left until the release is one pipeline: docker.yml starts when release-gpu.yml ends. Nothing else.)
allowed=" docker.yml:workflow_run "
fail=0
if [ $# -eq 0 ]; then set -- .github/workflows/*.yml; fi
for f in "$@"; do
  base=$(basename "$f")
  case "$base" in
    ci.yml)
      grep -qx 'name: CI' "$f" || { echo "$f: ci.yml must be named CI"; fail=1; }
      continue ;;
    starlings-ci.yml | starlings-candidate.yml) continue ;;
  esac
  # the events under `on:` (block form: "EVENT" lines and "push.KEY" for push's filters; one-line form: its words)
  events=$(awk '
    /^on:/ { on = 1; rest = $0; sub(/^on:[ ]*/, "", rest); sub(/[ ]*#.*$/, "", rest); if (rest != "") { gsub(/[][,]/, " ", rest); n = split(rest, w, " "); for (i = 1; i <= n; i++) print w[i] } next }
    on && /^[^ #]/ { exit }
    on && /^  [A-Za-z_]+:/ { ev = $1; sub(/:.*$/, "", ev); print ev; next }
    on && ev == "push" && /^    [a-z-]+:/ { k = $1; sub(/:.*$/, "", k); print "push." k }
  ' "$f")
  for ev in pull_request pull_request_target merge_group workflow_run; do
    if grep -qx "$ev" <<< "$events" && [[ "$allowed" != *" $base:$ev "* ]]; then
      echo "$f: starts on $ev: only ci.yml may (a pull request, a push or a timer starts one run, of CI)"; fail=1
    fi
  done
  if grep -qx push <<< "$events"; then
    # (a push of tags alone: a release; branches, branches-ignore, or no filter at all: every push to a branch)
    if grep -qxE 'push\.(branches|branches-ignore)' <<< "$events" || ! grep -qxE 'push\.(tags|tags-ignore)' <<< "$events"; then
      echo "$f: starts on a push to a branch: only ci.yml may (a pull request, a push or a timer starts one run, of CI)"; fail=1
    fi
  fi
done
if [ "$fail" = 0 ]; then echo "only ci.yml starts on a pull request, a merge-queue entry, a push to a branch or another workflow's run"; fi
exit "$fail"
