#!/usr/bin/env bash
# Did CI (ci.yml) pass on a commit, with its slow tier? Prints "success" (exit 0), or the latest run that would count, "no run" when there is none (exit 1),
# or why GitHub could not be read (exit 2). The runs that count: a push's, the nightly run's or a run by hand on the commit itself, and a run by hand on
# main that names the commit (gh workflow run ci.yml --ref main -f commit=COMMIT: its title is "CI of COMMIT (by hand)", and no push stops it). A pull
# request's run tests a merge with main and runs the fast gate, as a merge queue's does: they never count. Read by scripts/release_ready.sh, release.yml
# and release-gpu.yml; needs gh, signed in or with GH_TOKEN.
#
#   ci-passed.sh COMMIT [REPO]      (COMMIT: 40 hex digits; REPO: default GITHUB_REPOSITORY, else surya-koritala/Glyd)
set -euo pipefail
sha=${1:-}
repo=${2:-${GITHUB_REPOSITORY:-surya-koritala/Glyd}}
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "not a whole commit (40 hex digits): $sha"; exit 2; }
runs="repos/$repo/actions/workflows/ci.yml/runs"
line='"\(.event) \(.status) \(.conclusion // "-") \(.html_url)"'
named="[.workflow_runs[] | select(.display_title == \"CI of $sha (by hand)\")]"
n=$(gh api "$runs?head_sha=$sha&status=success&per_page=100" \
  --jq '[.workflow_runs[] | select(.event == "push" or .event == "schedule" or .event == "workflow_dispatch")] | length') || { echo "unreadable (gh api failed)"; exit 2; }
m=$(gh api "$runs?event=workflow_dispatch&branch=main&status=success&per_page=100" --jq "$named | length") || { echo "unreadable (gh api failed)"; exit 2; }
if [ "$n" -gt 0 ] || [ "$m" -gt 0 ]; then echo success; exit 0; fi
# (not passed: the newest run by hand that names it, else the newest run on the commit itself)
last=$(gh api "$runs?event=workflow_dispatch&branch=main&per_page=100" --jq "$named | .[0] // empty | $line") || { echo "unreadable (gh api failed)"; exit 2; }
[ -n "$last" ] || last=$(gh api "$runs?head_sha=$sha&per_page=1" --jq ".workflow_runs[0] // empty | $line") || { echo "unreadable (gh api failed)"; exit 2; }
echo "${last:-no run}"
exit 1
