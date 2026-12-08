#!/usr/bin/env bash
# Main's state, for ci.yml's two tiers (the fast gate on every pull request and push; the slow tier on main, nightly, by hand and with full-ci):
#
#   main-checks.sh gate    on main, when the run's fast gate failed: opens the one issue "Main: slow checks failing", or adds to it, with the
#                          failing jobs and the two latest merges (each passed its own gate; pull requests need not be up to date with main).
#   main-checks.sh slow    on main, when the run's slow jobs ended: a failure opens or adds to that issue with the commits since main's last green
#                          run; a run whose gate and slow jobs all passed closes it; slow jobs a newer push stopped say nothing.
#   main-checks.sh state   on a pull request: when main's last finished fast gate failed, a warning naming the commit main is red since and the
#                          issue. Never fails.
#
# Environment: GH_TOKEN, GH_REPO (owner/name); gate and slow: RUN_ID, SHA; slow: GATE (the gate job's result) and RESULTS (the results of the jobs
# it waits for, the gate's among them, spaces between). DRY_RUN=1 prints what it would do to the issue and changes nothing.
# By hand, reading only: GH_REPO=surya-koritala/Glyd bash .github/scripts/main-checks.sh state
set -uo pipefail

title="Main: slow checks failing"
gate_job="Fast gate"
server="${GITHUB_SERVER_URL:-https://github.com}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# the open issue's number and address, or nothing
open_issue() {
  gh issue list --repo "$GH_REPO" --state open --search "\"$title\" in:title" --json number,title,url \
    --jq "[.[] | select(.title == \"$title\")][0] // empty | \"\(.number) \(.url)\""
}

# one line a commit: its short hash and its first line
commit_lines() { jq -r '.[] | "- \(.sha[0:10]) \(.commit.message | split("\n")[0])"'; }

# the jobs of this run that failed, were cancelled or timed out, one line each with its address
failed_jobs() {
  gh api "repos/$GH_REPO/actions/runs/$RUN_ID/jobs?per_page=100" --paginate \
    --jq '.jobs[] | select(.conclusion == "failure" or .conclusion == "cancelled" or .conclusion == "timed_out") | "- \(.name) (\(.conclusion)): \(.html_url)"'
}

# adds the body to the open issue, or opens it
post() {
  local open
  open=$(open_issue | cut -d' ' -f1)
  if [ "${DRY_RUN:-}" = 1 ]; then
    echo "DRY_RUN: would ${open:+add to issue #$open}${open:-open \"$title\"}:"; cat "$1"; return 0
  fi
  if [ -n "$open" ]; then
    gh issue comment "$open" --repo "$GH_REPO" --body-file "$1"
  else
    gh label create "area: ci" --repo "$GH_REPO" --color 0E8A16 2>/dev/null || true
    gh issue create --repo "$GH_REPO" --title "$title" --label "area: ci" --body-file "$1"
  fi
}

run_url() { echo "$server/$GH_REPO/actions/runs/$RUN_ID"; }

case "${1:-}" in
  gate)
    failed=$(failed_jobs) || failed="(the run's jobs could not be read: see the run)"
    merges=$(gh api "repos/$GH_REPO/commits?sha=$SHA&per_page=2" | commit_lines) || merges="(could not be read)"
    {
      echo "The fast gate failed on main at ${SHA:0:10}: $(run_url)"
      echo
      echo "Jobs that failed:"
      echo "${failed:-"(none failed outright: see the run)"}"
      echo
      echo "The two latest merges (each passed its own gate; pull requests need not be up to date with main, so two that passed apart can fail together):"
      echo "$merges"
      echo
      echo "Fixing main comes first. This issue closes on the next run of main whose fast gate and slow checks all pass."
    } > "$tmp/body.md"
    post "$tmp/body.md"
    ;;

  slow)
    if [ "$GATE" != success ]; then echo "the fast gate did not pass ($GATE): the gate's own job reported it"; exit 0; fi
    case " $RESULTS " in
      *" failure "*) ;;
      *" cancelled "*)
        # (a newer push to main stops the older run's slow jobs: the newest run says)
        newest=$(gh api "repos/$GH_REPO/actions/workflows/ci.yml/runs?branch=main&event=push&per_page=1" --jq '.workflow_runs[0].id // empty') || newest=""
        if [ "${GITHUB_EVENT_NAME:-push}" = push ] && [ -n "$newest" ] && [ "$newest" != "$RUN_ID" ]; then
          echo "slow jobs of this run were stopped by a newer push to main (run $newest): nothing to report"; exit 0
        fi ;;
      *)
        open=$(open_issue | cut -d' ' -f1)
        if [ -z "$open" ]; then echo "main's fast gate and slow checks passed at ${SHA:0:10}; no issue is open"; exit 0; fi
        if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would close issue #$open"; exit 0; fi
        gh issue close "$open" --repo "$GH_REPO" --comment "Main's fast gate and slow checks all passed at ${SHA:0:10}: $(run_url). Closing; a failure on main opens it again."
        exit 0 ;;
    esac
    failed=$(failed_jobs) || failed="(the run's jobs could not be read: see the run)"
    # main's last run of this workflow that passed whole (a push, the nightly run or a run by hand: a pull request's tests a merge)
    last=$(gh api "repos/$GH_REPO/actions/workflows/ci.yml/runs?branch=main&status=success&per_page=50" \
      --jq '[.workflow_runs[] | select(.event == "push" or .event == "schedule" or .event == "workflow_dispatch")][0].head_sha // empty') || last=""
    {
      echo "A slow check failed on main at ${SHA:0:10}: $(run_url)"
      echo
      echo "Jobs that failed:"
      echo "${failed:-"(see the run)"}"
      echo
      if [ -n "$last" ]; then
        gh api "repos/$GH_REPO/compare/$last...$SHA" --jq '.commits' | commit_lines > "$tmp/commits" || : > "$tmp/commits"
        n=$(wc -l < "$tmp/commits" | tr -d ' ')
        echo "The commits since main's last green run (${last:0:10}): $n"
        tail -n 40 "$tmp/commits"
        [ "$n" -gt 40 ] && echo "(the last 40 of $n)"
      else
        echo "No green run of main was found among its last 50 that passed."
      fi
      echo
      echo "A pull request does not run these checks unless it is labeled full-ci (or, for Windows, the recorded plans and Starlings, unless it changes them). This issue closes on the next run of main whose fast gate and slow checks all pass."
    } > "$tmp/body.md"
    post "$tmp/body.md"
    ;;

  state)
    # the newest pushes to main first: the first whose gate finished says green or red; while red, older ones say since when
    runs=$(gh api "repos/$GH_REPO/actions/workflows/ci.yml/runs?branch=main&event=push&per_page=10" --jq '.workflow_runs[] | "\(.id) \(.head_sha)"') || {
      echo "main's runs could not be read"; exit 0; }
    state=""; since=""; since_run=""
    while read -r id sha; do
      [ -n "$id" ] || continue
      c=$(gh api "repos/$GH_REPO/actions/runs/$id/jobs?per_page=100" --jq "[.jobs[] | select(.name == \"$gate_job\" and .status == \"completed\")][0].conclusion // empty") || break
      case "$c" in
        success) state=${state:-green}; break ;;
        failure) state=red; since=$sha; since_run=$id ;;
      esac
    done <<< "$runs"
    case "$state" in
      green) echo "main's last finished fast gate passed" ;;
      red)
        issue=$(open_issue | cut -d' ' -f2)
        where=${issue:-"$server/$GH_REPO/actions/runs/$since_run"}
        echo "::warning title=Main is red::main is red since ${since:0:10}: $where (this pull request's own checks are not affected; a fix on main comes first)"
        echo "**main is red since \`${since:0:10}\`: $where**" >> "${GITHUB_STEP_SUMMARY:-/dev/null}" ;;
      *) echo "no finished fast gate among main's last 10 pushes" ;;
    esac
    exit 0
    ;;

  *) sed -n '2,15p' "$0"; exit 2 ;;
esac
