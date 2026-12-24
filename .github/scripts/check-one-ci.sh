#!/usr/bin/env bash
# One workflow for pull requests, pushes and timers: a pull request, a merge-queue entry or a push to a branch starts one run, of ci.yml (named CI), and
# nothing else. Fails when
#   - a file under .github/workflows is not one of the six that may be there (ci.yml; release.yml, a release from a version tag or by hand; runners.yml,
#     the AWS runners' scaler and image; codeql.yml, the security scan, once a day; Starlings' starlings-ci.yml and starlings-candidate.yml, another
#     project's) or a reusable piece that starts on nothing itself (`on: workflow_call` alone) and that one of the six calls
#     (`uses: ./.github/workflows/FILE`);
#   - any file but ci.yml starts on pull_request, pull_request_target, merge_group, workflow_run or a push to a branch (a push of tags alone is a release's,
#     and may);
#   - ci.yml is not named CI.
# Starlings' two workflows are another project's: they are allowed and their triggers not read.
# Run by ci.yml's Checks job (with the fork guard's lint); by hand: bash .github/scripts/check-one-ci.sh [FILES]
set -euo pipefail
cd "$(dirname "$0")/../.."
allowed="ci.yml release.yml runners.yml codeql.yml starlings-ci.yml starlings-candidate.yml"
fail=0
if [ $# -eq 0 ]; then
  shopt -s nullglob dotglob
  set -- .github/workflows/*
fi

# the events under `on:` (block form: "EVENT" lines and "push.KEY" for push's filters; one-line form: its words)
events() {
  awk '
    /^on:/ { on = 1; rest = $0; sub(/^on:[ ]*/, "", rest); sub(/[ ]*#.*$/, "", rest); if (rest != "") { gsub(/[][,]/, " ", rest); n = split(rest, w, " "); for (i = 1; i <= n; i++) print w[i] } next }
    on && /^[^ #]/ { exit }
    on && /^  [A-Za-z_]+:/ { ev = $1; sub(/:.*$/, "", ev); print ev; next }
    on && ev == "push" && /^    [a-z-]+:/ { k = $1; sub(/:.*$/, "", k); print "push." k }
  ' "$1"
}

for f in "$@"; do
  base=$(basename "$f")
  if [ -d "$f" ]; then echo "$f: a directory under .github/workflows: only the workflow files may be there"; fail=1; continue; fi
  case " $allowed " in
    *" $base "*) ;;
    *)
      # (a reusable piece: it starts on nothing itself, and one of the allowed files calls it)
      ev=$(events "$f" | sort -u | tr '\n' ' ')
      if [ "$ev" != "workflow_call " ]; then
        echo "$f: not one of the workflow files that may be here ($allowed) nor a reusable piece (on: workflow_call alone; it starts on: ${ev:-nothing it can read})"; fail=1; continue
      fi
      callers=""
      for a in $allowed; do
        [ -f ".github/workflows/$a" ] || continue
        if grep -Eq "^[[:space:]]+uses:[[:space:]]+\./\.github/workflows/$base([[:space:]]|$)" ".github/workflows/$a"; then callers="$callers $a"; fi
      done
      if [ -z "$callers" ]; then echo "$f: a reusable piece that none of $allowed calls: delete it, or call it from one of them"; fail=1; fi
      continue ;;
  esac
  case "$base" in
    ci.yml)
      grep -qx 'name: CI' "$f" || { echo "$f: ci.yml must be named CI"; fail=1; }
      continue ;;
    starlings-ci.yml | starlings-candidate.yml) continue ;;
  esac
  ev=$(events "$f")
  for e in pull_request pull_request_target merge_group workflow_run; do
    if grep -qx "$e" <<< "$ev"; then
      echo "$f: starts on $e: only ci.yml may (a pull request, a push or a timer starts one run, of CI)"; fail=1
    fi
  done
  if grep -qx push <<< "$ev"; then
    # (a push of tags alone: a release; branches, branches-ignore, or no filter at all: every push to a branch)
    if grep -qxE 'push\.(branches|branches-ignore)' <<< "$ev" || ! grep -qxE 'push\.(tags|tags-ignore)' <<< "$ev"; then
      echo "$f: starts on a push to a branch: only ci.yml may (a pull request, a push or a timer starts one run, of CI)"; fail=1
    fi
  fi
done
if [ "$fail" = 0 ]; then
  echo "only ci.yml starts on a pull request, a merge-queue entry, a push to a branch or another workflow's run; no workflow file but $allowed and the pieces they call"
fi
exit "$fail"
