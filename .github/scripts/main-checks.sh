#!/usr/bin/env bash
# Main's state, for ci.yml's two levels (the gate on every pull request and push; the full run every two hours when main changed, nightly, by hand and with
# full-ci):
#
#   main-checks.sh gate    on a push to main whose gate failed: opens the one issue "Main: slow checks failing", or adds to it, with the failing jobs and
#                          the two latest merges (each passed its own gate; pull requests need not be up to date with main). Not where every job that
#                          failed died with its runner (runner-lost.sh: the scaler runs them again), nor where the commit is no longer main's head and a
#                          later commit's gate has passed.
#   main-checks.sh full    on main, when a full run ended: a failure opens or adds to that issue with the commits since main's last full run that passed
#                          (not where every job that failed died with its runner, nor where a later full run of main has passed); a full run that passed
#                          closes it, unless the GPU job failed on main and has not passed there since (a full run does not run it).
#   main-checks.sh gpu     on main, when the GPU job passed (a push's, or task=gpu by hand): an issue whose every report was a GPU failure alone closes; else
#                          the pass is noted, for the full run's close.
#   main-checks.sh state   on a pull request: when main's last finished fast gate failed, a warning naming the commit main is red since and the
#                          issue. Never fails.
#
# Environment: GH_TOKEN, GH_REPO (owner/name); gate, full and gpu: RUN_ID, SHA; full: FULL (the result of the run's `Full tier` job); gpu: GATE (the
# result of the run's `Fast gate` job: skipped for task=gpu). DRY_RUN=1 prints what it would do to the issue and changes nothing.
# Each report on the issue ends with a mark the reader does not see: `<!-- main-checks: gpu -->` (the GPU job alone failed), `gpu+` (it and others), `other`
# (others alone), `gpu-passed` (the GPU job passed on main since).
# By hand, reading only: GH_REPO=surya-koritala/Glyd bash .github/scripts/main-checks.sh state
set -uo pipefail
# shellcheck source=runner-lost.sh
. "$(dirname "$0")/runner-lost.sh"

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

# the jobs of this run that failed, were cancelled or timed out, one line each with its address ("- NAME (CONCLUSION): URL"), and the words that it died
# with its runner where it did; $tmp/failed: "ID<tab>line" of each; $tmp/own: the lines of those that failed of themselves, the result jobs apart
failed_jobs() {
  local id line
  : > "$tmp/own"
  gh api "repos/$GH_REPO/actions/runs/$RUN_ID/jobs?per_page=100" --paginate \
    --jq '.jobs[] | select(.conclusion == "failure" or .conclusion == "cancelled" or .conclusion == "timed_out") | "\(.id)\t- \(.name) (\(.conclusion)): \(.html_url)"' \
    > "$tmp/failed" || return 1
  while IFS=$'\t' read -r id line; do
    case "$line" in
      "- Fast gate ("* | "- Full tier ("* | "- CI result ("*) echo "$line" ;;
      *)
        if died_with_runner "$GH_REPO" "$id"; then
          echo "$line (its runner shut down or was taken back mid-job: the scaler runs it again once the run has ended)"
        else
          echo "$line"; echo "$line" >> "$tmp/own"
        fi ;;
    esac
  done < "$tmp/failed"
}

# where this run's commit is no longer main's head and a later run of main of the same kind has passed its result job ($1: `Fast gate` or `Full tier`;
# $2: a jq test of the runs that count): that run's commit and address
passed_since() {
  local head created id sha
  head=$(gh api "repos/$GH_REPO/commits/main" --jq .sha) || return 0
  [ -n "$head" ] && [ "$head" != "$SHA" ] || return 0
  created=$(gh api "repos/$GH_REPO/actions/runs/$RUN_ID" --jq .created_at) || return 0
  gh api "repos/$GH_REPO/actions/workflows/ci.yml/runs?branch=main&per_page=30" |
    jq -r --arg c "$created" --arg s "$SHA" ".workflow_runs[] | select(.created_at > \$c and .head_sha != \$s and ($2)) | \"\\(.id) \\(.head_sha)\"" |
    while read -r id sha; do
      if [ "$(gh api "repos/$GH_REPO/actions/runs/$id/jobs?per_page=100" --jq "[.jobs[] | select(.name == \"$1\" and .conclusion == \"success\")] | length")" -gt 0 ]; then
        echo "${sha:0:10} $server/$GH_REPO/actions/runs/$id"; break
      fi
    done
}

# ends the script, saying why, where the run opens nothing: every job that failed (the result jobs apart) died with its runner, or the run's commit is no
# longer main's head and a later run of main has passed ($1, $2: as passed_since)
nothing_to_open() {
  local later
  if [ ! -s "$tmp/own" ] && cut -f2 "$tmp/failed" | grep -qv '^- \(Fast gate\|Full tier\|CI result\) ('; then
    echo "every job of run $RUN_ID that failed died with its runner (a machine shut down or taken back mid-job): the scaler runs them again once the run has ended; no issue"
    exit 0
  fi
  later=$(passed_since "$1" "$2")
  if [ -n "$later" ]; then
    echo "run $RUN_ID is of ${SHA:0:10}, which is not main's head now, and a later run of main passed ($later): no issue"
    exit 0
  fi
}

# adds the body to the open issue, or opens it
post() {
  local open
  open=$(open_issue | cut -d' ' -f1)
  if [ "${DRY_RUN:-}" = 1 ]; then
    if [ -n "$open" ]; then echo "DRY_RUN: would add to issue #$open:"; else echo "DRY_RUN: would open \"$title\":"; fi
    cat "$1"; return 0
  fi
  if [ -n "$open" ]; then
    gh issue comment "$open" --repo "$GH_REPO" --body-file "$1"
  else
    gh label create "area: ci" --repo "$GH_REPO" --color 0E8A16 2>/dev/null || true
    gh issue create --repo "$GH_REPO" --title "$title" --label "area: ci" --body-file "$1"
  fi
}

run_url() { echo "$server/$GH_REPO/actions/runs/$RUN_ID"; }

# a report's mark from its failed jobs (failed_jobs' lines on stdin): gpu (the GPU job alone, with the result jobs that fail with it), gpu+ or other
mark_of() {
  awk '/^- / { name = substr($0, 3); sub(/ \((failure|cancelled|timed_out)\): .*$/, "", name)
               if (name == "Fast gate" || name == "Full tier" || name == "CI result") next
               if (name ~ /^GPU \//) gpu = 1; else other = 1 }
       END { print (gpu && !other) ? "gpu" : (gpu ? "gpu+" : "other") }'
}

# the marks of the open issue's reports, oldest first, one a line
marks() {
  gh issue view "$1" --repo "$GH_REPO" --json body,comments --jq '[.body] + [.comments[].body] | .[]' | grep -o '<!-- main-checks: [a-z+-]* -->' |
    sed 's/<!-- main-checks: \(.*\) -->/\1/'
}

# whether the GPU job failed on main after its last pass there, by the open issue's marks
gpu_owed() { marks "$1" | awk '$1 == "gpu" || $1 == "gpu+" { owed = 1 } $1 == "gpu-passed" { owed = 0 } END { exit owed ? 0 : 1 }'; }

# the commit of main's newest run whose `Full tier` job passed (a timer's or one by hand on main that names no other commit), or nothing
last_full() {
  local id sha
  gh api "repos/$GH_REPO/actions/workflows/ci.yml/runs?branch=main&per_page=30" \
    --jq '.workflow_runs[] | select((.event == "schedule" or .event == "workflow_dispatch") and (.display_title | startswith("CI of ") | not)) | "\(.id) \(.head_sha)"' |
    while read -r id sha; do
      [ "$id" != "$RUN_ID" ] || continue
      if [ "$(gh api "repos/$GH_REPO/actions/runs/$id/jobs?per_page=100" --jq '[.jobs[] | select(.name == "Full tier" and .conclusion == "success")] | length')" -gt 0 ]; then
        echo "$sha"; break
      fi
    done
}

case "${1:-}" in
  gate)
    failed=$(failed_jobs) || { failed="(the run's jobs could not be read: see the run)"; : > "$tmp/failed"; echo "$failed" > "$tmp/own"; }
    nothing_to_open "$gate_job" '.event == "push"'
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
      echo "Fixing main comes first. This issue closes on the next full run of main that passes (one the GPU job has also passed since its failure here, as a"
      echo "full run does not run it; a failure of the GPU job alone closes on its next pass on main)."
      echo
      echo "<!-- main-checks: $(mark_of < "$tmp/own") -->"
    } > "$tmp/body.md"
    post "$tmp/body.md"
    ;;

  full)
    if [ "$FULL" = success ]; then
      open=$(open_issue | cut -d' ' -f1)
      if [ -z "$open" ]; then echo "main's full run passed at ${SHA:0:10}; no issue is open"; exit 0; fi
      # (a full run does not run the GPU job: a GPU failure on main stays open until the GPU job passes there)
      if gpu_owed "$open"; then
        {
          echo "Main's full run passed at ${SHA:0:10}: $(run_url). The GPU job failed on main and has not passed there since, and a full run does not run it:"
          echo "this stays open until it does (the next push to main that changes the engine runs it; by hand: gh workflow run ci.yml --ref main -f task=gpu)."
        } > "$tmp/body.md"
        if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would add to issue #$open:"; cat "$tmp/body.md"; exit 0; fi
        gh issue comment "$open" --repo "$GH_REPO" --body-file "$tmp/body.md"
        exit 0
      fi
      if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would close issue #$open"; exit 0; fi
      gh issue close "$open" --repo "$GH_REPO" --comment "Main's full run passed at ${SHA:0:10}: $(run_url). Closing; a failure on main opens it again."
      exit 0
    fi
    if [ "$FULL" = cancelled ]; then echo "the full run was cancelled: nothing to report"; exit 0; fi
    failed=$(failed_jobs) || { failed="(the run's jobs could not be read: see the run)"; : > "$tmp/failed"; echo "$failed" > "$tmp/own"; }
    nothing_to_open "Full tier" '(.event == "schedule" or .event == "workflow_dispatch") and (.display_title | startswith("CI of ") | not)'
    last=$(last_full) || last=""
    {
      echo "Main's full run failed at ${SHA:0:10}: $(run_url)"
      echo
      echo "Jobs that failed:"
      echo "${failed:-"(see the run)"}"
      echo
      if [ -n "$last" ]; then
        gh api "repos/$GH_REPO/compare/$last...$SHA" --jq '.commits' | commit_lines > "$tmp/commits" || : > "$tmp/commits"
        n=$(wc -l < "$tmp/commits" | tr -d ' ')
        echo "The commits since main's last full run that passed (${last:0:10}): $n"
        tail -n 40 "$tmp/commits"
        [ "$n" -gt 40 ] && echo "(the last 40 of $n)"
      else
        echo "No full run of main that passed was found among its last 30."
      fi
      echo
      echo "A pull request does not run these checks unless it is labeled full-ci (or, for the recorded plans, the kernels and Starlings, unless it changes them). This issue closes on the next full run of main that passes."
      echo
      echo "<!-- main-checks: other -->"
    } > "$tmp/body.md"
    post "$tmp/body.md"
    ;;

  gpu)
    open=$(open_issue | cut -d' ' -f1)
    if [ -z "$open" ]; then echo "the GPU job passed on main at ${SHA:0:10}; no issue is open"; exit 0; fi
    # (an issue whose every report was the GPU job's alone closes on its pass, where this run's gate did not fail: a full run would not test it again)
    if [ "${GATE:-}" != failure ] && [ -n "$(marks "$open")" ] && ! marks "$open" | grep -qvx 'gpu\|gpu-passed'; then
      if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would close issue #$open"; exit 0; fi
      gh issue close "$open" --repo "$GH_REPO" --comment "The GPU job passed on main at ${SHA:0:10}: $(run_url). Every report here was a failure of the GPU job alone: closing; a failure on main opens it again."
      exit 0
    fi
    {
      echo "The GPU job passed on main at ${SHA:0:10}: $(run_url). This stays open for the other failures here: it closes on the next full run of main that passes."
      echo
      echo "<!-- main-checks: gpu-passed -->"
    } > "$tmp/body.md"
    if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would add to issue #$open:"; cat "$tmp/body.md"; exit 0; fi
    gh issue comment "$open" --repo "$GH_REPO" --body-file "$tmp/body.md"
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

  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
