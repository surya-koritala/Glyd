#!/usr/bin/env bash
# Main's state, for ci.yml's two levels (the gate on every pull request and push; the full run every two hours when main changed, nightly, by hand and with
# full-ci):
#
#   main-checks.sh gate    on a push to main whose gate failed: opens the one issue "Main: slow checks failing", or adds to it, with the failing jobs and
#                          the pull requests landed since main's last push whose run passed (the two latest merges where that cannot be read). Not where every job that
#                          failed died with its runner (runner-lost.sh: the scaler runs them again), nor where the commit is no longer main's head and a
#                          later commit's gate has passed.
#   main-checks.sh full    on main, when a full run ended: a failure opens or adds to that issue with the commits since main's last full run that passed
#                          (not where every job that failed died with its runner, nor where a later full run of main has passed); a full run that passed
#                          closes it, unless the GPU job failed on main and has not passed there since (a full run does not run it).
#   main-checks.sh gpu     on main, when the GPU job passed (a push's, or task=gpu by hand): an issue whose every report was a GPU failure alone (or a
#                          Starlings night's that has passed since) closes; else the pass is noted, for the full run's close.
#   main-checks.sh starlings  on main, when a run of starlings-ci.yml (Starlings' nightly: every OS, the Windows partitions, the dependency policy with
#                          warnings as errors) ended: a failure opens or adds to that issue (marked `starlings`; not where every job that failed died with
#                          its runner); a pass closes an issue whose every report was a Starlings night's (or the GPU job's, passed since), else notes the pass (`starlings-passed`), and
#                          ci.yml's full run does not close the issue while a Starlings failure has not passed since.
#   main-checks.sh state   on a pull request: when main's last finished fast gate failed, a warning naming the commit main is red since and the
#                          issue. Never fails.
#   main-checks.sh selftest  gate and full against a made-up GitHub (no network): run 48555046481, a job lost with its spot machine, opens nothing;
#                          the same run with a test failed of itself opens the issue (ci.yml's Checks job runs it).
#
# Environment: GH_TOKEN, GH_REPO (owner/name); gate, full, gpu and starlings: RUN_ID, SHA; starlings: RESULT (`success` where every job of the run passed); full: FULL (the result of the run's `Full tier` job); gpu: GATE (the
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

# whether Starlings' nightly failed on main after its last pass there, by the open issue's marks
starlings_owed() { marks "$1" | awk '$1 == "starlings" { owed = 1 } $1 == "starlings-passed" { owed = 0 } END { exit owed ? 0 : 1 }'; }

# whether every report of the open issue is of a kind that passes by itself on main (the GPU job's alone, a Starlings night's) or a pass of one
by_kind() {
  local m
  m=$(marks "$1")
  [ -n "$m" ] && ! grep -qvx 'gpu\|gpu-passed\|starlings\|starlings-passed' <<< "$m"
}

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
    # (the pull requests landed since main's last push whose run passed: this run checked all of them, ci.yml's `changes`; the two latest merges where
    # that run cannot be read)
    green=$(gh api "repos/$GH_REPO/actions/workflows/ci.yml/runs?branch=main&event=push&status=success&per_page=1" --jq '.workflow_runs[0].head_sha // empty' 2> /dev/null) || green=""
    landed=""
    if [[ "$green" =~ ^[0-9a-f]{40}$ ]] && [ "$green" != "$SHA" ]; then
      landed=$(gh api "repos/$GH_REPO/compare/$green...$SHA" --jq '.commits' 2> /dev/null | commit_lines | grep -E '^- [0-9a-f]+ (Land #[0-9]+|.*\(#[0-9]+\)$)') || landed=""
    fi
    if [ -z "$landed" ]; then merges=$(gh api "repos/$GH_REPO/commits?sha=$SHA&per_page=2" | commit_lines) || merges="(could not be read)"; fi
    {
      echo "The fast gate failed on main at ${SHA:0:10}: $(run_url)"
      echo
      echo "Jobs that failed:"
      echo "${failed:-"(none failed outright: see the run)"}"
      echo
      if [ -n "$landed" ]; then
        echo "The pull requests landed since main's last run that passed (${green:0:10}); the slow checks run after the merge, so one of these broke it:"
        echo "$landed"
      else
        echo "The two latest merges (each passed its own gate; pull requests need not be up to date with main, so two that passed apart can fail together):"
        echo "$merges"
      fi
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
      # (nor does it run Starlings' other systems: a Starlings night that failed stays open until a Starlings night passes)
      if starlings_owed "$open"; then
        echo "main's full run passed at ${SHA:0:10}, but Starlings' nightly failed on main and has not passed since: issue #$open stays open"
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
    # (an issue whose every report was the GPU job's alone, or a Starlings night's that has passed since, closes on its pass, where this run's gate did not
    # fail: a full run would not test it again. A note that Starlings' night passed holds nothing open: issue 1723, 2026-12-24)
    if [ "${GATE:-}" != failure ] && by_kind "$open" && ! starlings_owed "$open"; then
      if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would close issue #$open"; exit 0; fi
      gh issue close "$open" --repo "$GH_REPO" --comment "The GPU job passed on main at ${SHA:0:10}: $(run_url). Every failure reported here was the GPU job's alone, or a Starlings night's that has passed since: closing; a failure on main opens it again."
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

  starlings)
    open=$(open_issue | cut -d' ' -f1)
    if [ "$RESULT" = success ]; then
      if [ -z "$open" ]; then echo "Starlings' nightly passed on main at ${SHA:0:10}; no issue is open"; exit 0; fi
      if by_kind "$open" && ! gpu_owed "$open"; then
        if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would close issue #$open"; exit 0; fi
        gh issue close "$open" --repo "$GH_REPO" --comment "Starlings' nightly passed on main at ${SHA:0:10}: $(run_url). Every failure reported here was a Starlings night's, or the GPU job's that has passed since: closing; a failure on main opens it again."
        exit 0
      fi
      {
        echo "Starlings' nightly passed on main at ${SHA:0:10}: $(run_url). This stays open for the other failures here: it closes on the next full run of main that passes."
        echo
        echo "<!-- main-checks: starlings-passed -->"
      } > "$tmp/body.md"
      if [ "${DRY_RUN:-}" = 1 ]; then echo "DRY_RUN: would add to issue #$open:"; cat "$tmp/body.md"; exit 0; fi
      gh issue comment "$open" --repo "$GH_REPO" --body-file "$tmp/body.md"
      exit 0
    fi
    if [ "$RESULT" = cancelled ]; then echo "Starlings' nightly was cancelled: nothing to report"; exit 0; fi
    failed=$(failed_jobs) || { failed="(the run's jobs could not be read: see the run)"; : > "$tmp/failed"; echo "$failed" > "$tmp/own"; }
    # (its result job, which fails where a partition did, is not a failure of its own)
    grep -v '^- Core (windows-latest) (' "$tmp/own" > "$tmp/own2" || true; mv "$tmp/own2" "$tmp/own"
    if [ ! -s "$tmp/own" ] && [ -s "$tmp/failed" ]; then
      echo "every job of run $RUN_ID that failed died with its runner or is the run's result job: no issue"
      exit 0
    fi
    {
      echo "Starlings' nightly (starlings-ci.yml: every OS, the Windows partitions, the dependency policy with warnings as errors) failed on main at ${SHA:0:10}: $(run_url)"
      echo
      echo "Jobs that failed:"
      echo "${failed:-"(see the run)"}"
      echo
      echo "A pull request runs these only when it is labeled full-ci; ci.yml's full run has Starlings on Linux x86_64 alone. This issue closes on the next"
      echo "Starlings night that passes (where every report here is a Starlings night's), else on the next full run of main that passes after it."
      echo
      echo "<!-- main-checks: starlings -->"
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

  selftest)
    # A made-up GitHub: gh is a script that answers from files named by the request's path ($fx/<path with / ? & = as _>), applies --jq, gives a log
    # with terminal escape sequences only with --allow-escape-sequences (as gh 2.106 on GitHub's runners) and lists no open issue but the one of $fx/open,
    # whose reports are $fx/reports.
    fx="$tmp/fx"; mkdir -p "$fx" "$tmp/bin"
    cat > "$tmp/bin/gh" <<'GH'
#!/usr/bin/env bash
case "$1 ${2:-}" in
  "issue list") [ -e "$FX/open" ] && cat "$FX/open"; exit 0 ;;
  "issue view") cat "$FX/reports"; exit 0 ;;
  issue*) exit 0 ;;
esac
shift; path=""; q=""; esc=0
while [ $# -gt 0 ]; do
  case "$1" in --jq) q=$2; shift 2 ;; --allow-escape-sequences) esc=1; shift ;; -*) shift ;; *) path=$1; shift ;; esac
done
f="$FX/$(printf '%s' "$path" | tr '/?&=' '____')"
[ -e "$f" ] || { echo "gh: Not Found (HTTP 404)" >&2; exit 1; }
if [ "$esc" = 0 ] && grep -q $'\033' "$f"; then echo "the response contains terminal escape sequences; pass --allow-escape-sequences to output it anyway" >&2; exit 1; fi
if [ -n "$q" ]; then jq -r "$q" "$f"; else cat "$f"; fi
GH
    chmod +x "$tmp/bin/gh"
    put() { printf '%s' "$1" | tr '/?&=' '____' | sed "s|^|$fx/|"; }
    bad() { echo "main-checks selftest: $*" >&2; exit 1; }
    head_sha=4ee98dab12da27b378ba118f58ed738c0c45324c
    # (run 48555046481 on 2026-12-10: tests-a's machine taken back at 13:25 UTC; the gate and the result failed after it)
    tests_a="The Rust engine (tests, the Rust glyd's routing) (tests-a)"
    lost_run() { # run tests-a's step conclusion, its annotation, its log's last line [the job's name, where it is not tests-a]
      jq -n --arg r "$1" --arg n "${5:-$tests_a}" '{jobs: [
        {id: 1, name: $n, conclusion: "failure", html_url: "https://github.com/owner/repo/actions/runs/\($r)/job/1"},
        {id: 2, name: "Fast gate", conclusion: "failure", html_url: "https://github.com/owner/repo/actions/runs/\($r)/job/2"},
        {id: 3, name: "CI result", conclusion: "failure", html_url: "https://github.com/owner/repo/actions/runs/\($r)/job/3"},
        {id: 4, name: "Build & Test", conclusion: "success", html_url: "https://github.com/owner/repo/actions/runs/\($r)/job/4"}]}' > "$(put "repos/owner/repo/actions/runs/$1/jobs?per_page=100")"
      jq -n --arg st "$2" '{conclusion: "failure", steps: [{name: "Set up job", conclusion: "success"}, {name: "Run ./.github/actions/pc-job", conclusion: "success"},
        {name: "The engine'"'"'s tests, part a (the development build)", conclusion: $st}, {name: "The engine'"'"'s tests, part b (the development build)", conclusion: "skipped"},
        {name: "Complete job", conclusion: "success"}]}' > "$(put repos/owner/repo/actions/jobs/1)"
      jq -n --arg m "$3" '[{path: ".github", annotation_level: "failure", message: $m}]' > "$(put repos/owner/repo/check-runs/1/annotations)"
      printf '2026-12-10T13:25:10.7620885Z test logits::tests::mistral_noise_floor ... \033[33mignored\033[0m\n%s\n' "$4" > "$(put repos/owner/repo/actions/jobs/1/logs)"
    }
    jq -n --arg s "$head_sha" '{sha: $s}' > "$(put repos/owner/repo/commits/main)"
    jq -n --arg s "$head_sha" '[{sha: $s, commit: {message: "Merge pull request #1004 from owner/land/batch-1210-1305"}}]' > "$(put "repos/owner/repo/commits?sha=$head_sha&per_page=2")"
    jq -n '{workflow_runs: []}' > "$(put "repos/owner/repo/actions/workflows/ci.yml/runs?branch=main&per_page=30")"
    for mode in gate full; do
      lost_run 48555046481 cancelled "The operation was canceled." "2026-12-10T13:25:14.4147467Z ##[error]The runner has received a shutdown signal. This can happen when the runner service is stopped"
      out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=48555046481 SHA=$head_sha FULL=failure DRY_RUN=1 bash "$0" "$mode" 2>&1) \
        || bad "$mode: run 48555046481 ended $?: $out"
      case "$out" in *"died with its runner"*"no issue"*) ;; *) bad "$mode: run 48555046481, its one failed job lost with its machine, was not let pass: $out" ;; esac
      case "$out" in *"would open"* | *"would add"*) bad "$mode: run 48555046481 opened the issue: $out" ;; esac
      lost_run 48555046482 failure "Process completed with exit code 101." "test result: FAILED. 79 passed; 1 failed"
      out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=48555046482 SHA=$head_sha FULL=failure DRY_RUN=1 bash "$0" "$mode" 2>&1) \
        || bad "$mode: the failed run ended $?: $out"
      case "$out" in *"would open"*"tests-a) (failure)"*"<!-- main-checks: other -->"*) ;; *) bad "$mode: a test failed of itself did not open the issue: $out" ;; esac
    done
    # (the GPU tests in two parts, each a job of the run named "GPU / GPU (sm_89, N of 2, ...)": a part lost with its L4 machine opens nothing; a part that
    # failed of itself opens the issue marked as the GPU job's alone)
    gpu1="GPU / GPU (sm_89, 1 of 2, the kernels and every family's logits)"
    lost_run 48555046483 cancelled "The operation was canceled." "2026-12-10T13:25:14.4147467Z ##[error]The runner has received a shutdown signal. This can happen when the runner service is stopped" "$gpu1"
    out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=48555046483 SHA=$head_sha DRY_RUN=1 bash "$0" gate 2>&1) || bad "gate: the GPU part lost ended $?: $out"
    case "$out" in *"died with its runner"*"no issue"*) ;; *) bad "gate: a GPU part lost with its machine was not let pass: $out" ;; esac
    lost_run 48555046484 failure "Process completed with exit code 1." "moecheck peak GPU memory: 12410 MiB (0 MiB before it) of the card's 16376 MiB" "$gpu1"
    out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=48555046484 SHA=$head_sha DRY_RUN=1 bash "$0" gate 2>&1) || bad "gate: the GPU part failed ended $?: $out"
    case "$out" in *"would open"*"1 of 2"*"<!-- main-checks: gpu -->"*) ;; *) bad "gate: a GPU part failed of itself did not open the issue as the GPU job's: $out" ;; esac
    # (the same with main's last push that passed known: the pull requests landed since it are named, a batch's members and one merged by its author)
    green_sha=1111111111111111111111111111111111111111
    jq -n --arg s "$green_sha" '{workflow_runs: [{head_sha: $s}]}' > "$(put "repos/owner/repo/actions/workflows/ci.yml/runs?branch=main&event=push&status=success&per_page=1")"
    jq -n '{commits: [{sha: "aaaaaaaaaaaa", commit: {message: "Land #1201\n\nSigned-off-by: x"}}, {sha: "bbbbbbbbbbbb", commit: {message: "A fix of the engine (#1202)"}},
      {sha: "cccccccccccc", commit: {message: "Merge pull request #1203 from owner/land/batch-1217-1800"}}, {sha: "dddddddddddd", commit: {message: "Land #1204"}}]}' \
      > "$(put "repos/owner/repo/compare/$green_sha...$head_sha")"
    out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=48555046484 SHA=$head_sha DRY_RUN=1 bash "$0" gate 2>&1) || bad "gate: with a run that passed ended $?: $out"
    case "$out" in *"landed since main's last run that passed (1111111111)"*"Land #1201"*"(#1202)"*"Land #1204"*) ;; *) bad "gate: the pull requests landed since the last run that passed were not named: $out" ;; esac
    case "$out" in *"Merge pull request #1203"*) bad "gate: a batch's merge commit was listed as a pull request: $out" ;; esac
    rm -f "$(put "repos/owner/repo/actions/workflows/ci.yml/runs?branch=main&event=push&status=success&per_page=1")"
    # (Starlings' nightly: run 49455754055 on 2026-12-15, its dependency policy failed of itself on a yanked crate, opens the issue marked as a Starlings
    # night's; a night whose only failed jobs died with their runners opens nothing)
    lost_run 49455754055 failure "Process completed with exit code 1." "advisories FAILED, bans ok, licenses ok, sources ok" "Dependency policy"
    out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=49455754055 SHA=$head_sha RESULT=failure DRY_RUN=1 bash "$0" starlings 2>&1) || bad "starlings: ended $?: $out"
    case "$out" in *"would open"*"Dependency policy (failure)"*"<!-- main-checks: starlings -->"*) ;; *) bad "starlings: a failed night did not open the issue: $out" ;; esac
    lost_run 49455754056 cancelled "The operation was canceled." "2026-12-10T13:25:14.4147467Z ##[error]The runner has received a shutdown signal. This can happen when the runner service is stopped" "Dependency policy"
    out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=49455754056 SHA=$head_sha RESULT=failure DRY_RUN=1 bash "$0" starlings 2>&1) || bad "starlings: ended $?: $out"
    case "$out" in *"would open"* | *"would add"*) bad "starlings: a night whose job died with its runner opened the issue: $out" ;; esac
    # (the open issue on a pass of the GPU job or of Starlings' night: closed where each failure reported is one of theirs that has passed since, left open
    # with a note where another is owed)
    echo "7 https://github.com/owner/repo/issues/7" > "$fx/open"
    closes() { # closes MODE yes|no MARKS...
      local mode=$1 want=$2 got=no; shift 2
      printf '<!-- main-checks: %s -->\n' "$@" > "$fx/reports"
      out=$(PATH="$tmp/bin:$PATH" FX="$fx" GH_REPO=owner/repo RUN_ID=48555046484 SHA=$head_sha GATE=success RESULT=success DRY_RUN=1 bash "$0" "$mode" 2>&1) || bad "$mode on $*: ended $?: $out"
      case "$out" in *"would close issue #7"*) got=yes ;; *"would add to issue #7"*) ;; *) bad "$mode on $*: neither closed nor noted: $out" ;; esac
      [ "$got" = "$want" ] || bad "$mode on $*: closed: $got, not $want: $out"
    }
    closes gpu yes gpu; closes gpu yes gpu gpu-passed gpu; closes gpu yes gpu gpu starlings-passed; closes gpu yes gpu starlings starlings-passed
    closes gpu no gpu other; closes gpu no gpu+; closes gpu no gpu starlings; closes gpu no gpu starlings-passed starlings
    closes starlings yes starlings; closes starlings yes starlings gpu gpu-passed; closes starlings no starlings gpu; closes starlings no starlings other
    rm -f "$fx/open" "$fx/reports"
    echo "main-checks selftest: run 48555046481 (a job lost with its spot machine) opens nothing, at the gate and in a full run; a test failed of itself opens the issue;"
    echo "  a part of the GPU tests lost with its machine opens nothing, and one failed of itself opens it marked as the GPU job's, naming the pull requests"
    echo "  landed since main's last run that passed; a Starlings night that failed"
    echo "  opens it marked as Starlings', one whose job died with its runner opens nothing"
    ;;

  *) sed -n '2,27p' "$0"; exit 2 ;;
esac
