#!/usr/bin/env bash
# Did CI's full run (ci.yml) pass on a commit? Prints "success" (exit 0), or the newest run that could count and where it stands, "no run" when there is none
# (exit 1), or why GitHub could not be read (exit 2). A run counts when its job `Full tier` passed (the gate, the three systems in the release build, the
# minimum Rust, the recorded plans, the release build's tests, the kernels' compile) and it is a run of the commit itself, a push's, a timer's or one by
# hand, or a run by hand on main that names the commit (gh workflow run ci.yml --ref main -f commit=COMMIT: its title is "CI of COMMIT (by hand)", and no
# push stops it). A pull request's run tests a merge with main, as a merge queue's does: they never count. Read by scripts/release_ready.sh, release.yml and
# release-gpu.yml; needs gh, signed in or with GH_TOKEN.
#
#   ci-passed.sh COMMIT [REPO]      (COMMIT: 40 hex digits; REPO: default GITHUB_REPOSITORY, else surya-koritala/Glyd)
set -euo pipefail
sha=${1:-}
repo=${2:-${GITHUB_REPOSITORY:-surya-koritala/Glyd}}
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] || { echo "not a whole commit (40 hex digits): $sha"; exit 2; }
runs="repos/$repo/actions/workflows/ci.yml/runs"
# (the runs that could count, newest first: "<id> <status> <conclusion> <url>")
cands=$({ gh api "$runs?head_sha=$sha&per_page=50" \
    --jq '.workflow_runs[] | select(.event == "push" or .event == "schedule" or .event == "workflow_dispatch") | "\(.created_at) \(.id) \(.status) \(.conclusion // "-") \(.html_url)"' &&
  gh api "$runs?event=workflow_dispatch&branch=main&per_page=100" \
    --jq ".workflow_runs[] | select(.display_title == \"CI of $sha (by hand)\") | \"\\(.created_at) \\(.id) \\(.status) \\(.conclusion // \"-\") \\(.html_url)\""
} | sort -r | cut -d' ' -f2-) || { echo "unreadable (gh api failed)"; exit 2; }
[ -n "$cands" ] || { echo "no run"; exit 1; }
while read -r id status conclusion url; do
  full=$(gh api "repos/$repo/actions/runs/$id/jobs?per_page=100" --jq '[.jobs[] | select(.name == "Full tier")][0] // empty | "\(.status) \(.conclusion // "-")"') \
    || { echo "unreadable (gh api failed)"; exit 2; }
  if [ "$full" = "completed success" ]; then echo success; exit 0; fi
done <<< "$cands"
read -r id status conclusion url <<< "$(head -1 <<< "$cands")"
echo "no run whose Full tier passed; the newest: $status $conclusion $url"
exit 1
