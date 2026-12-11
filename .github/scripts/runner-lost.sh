# shellcheck shell=bash
# Sourced by .github/scripts/main-checks.sh and .github/scripts/aws/runners.sh: whether a job died with its runner, not of its own work. A machine that
# shut down or was taken back mid-job (AWS reclaiming a spot machine, a machine stopped under a job) ends the job `failure`, the step it was on
# `cancelled`, with "The runner has received a shutdown signal" in the job's log; where the machine went at once, the job's annotation says the runner
# "lost communication with the server". Such a job is run again once by the scaler (aws/runners.sh: `lost`, and `reclaim` for a spot machine), and
# never opens the rolling issue "Main: slow checks failing" by itself.
#
# Any one of three readings says so:
#   - the job's annotations say the runner lost communication with the server or received a shutdown signal;
#   - the job's own record: it ended `failure` with a step `cancelled` and none `failed`, and its annotations say nothing but that the operation was
#     canceled (a job past its time limit has the same steps, and its annotation says it "exceeded the maximum execution time"). From 2026-12-06 to
#     2026-12-10, 11 jobs of ci.yml ended so, each on an AWS machine taken back and each with the shutdown signal in its log, and no job that failed of
#     itself;
#   - the job's log says "The runner has received a shutdown signal". gh 2.106 (on GitHub's runner image) refuses to print a response with terminal
#     escape sequences, which a job's log is full of, without --allow-escape-sequences, a flag that older gh (the PC's 2.46) does not know: the log is
#     asked for with it, and again without it where gh does not know it; it is read whole into a file and then searched.
# (2026-12-10, run 48555046481: tests-a's spot machine was taken back and the rolling issue opened, as its annotation said only that the operation was
# canceled and gh on GitHub's runner refused its log.)
#
#   died_with_runner OWNER/REPO JOB_ID     status 0 where the job died with its runner; a reading that could not be made is said on stderr
died_with_runner() {
  local repo=$1 id=$2 d rc=1 ann_read=1 shape
  d=$(mktemp -d)
  # (the annotations)
  if gh api "repos/$repo/check-runs/$id/annotations" > "$d/ann.json" 2> "$d/err" && jq -r '.[].message' "$d/ann.json" > "$d/ann" 2>> "$d/err"; then
    if grep -qE 'lost communication with the server|received a shutdown signal' "$d/ann"; then rm -rf "$d"; return 0; fi
  else
    ann_read=0; echo "runner-lost: job $id: its annotations not read: $(head -c 200 "$d/err" | tr '\n' ' ')" >&2
  fi
  # (the job's own record, where its annotations were read and say no more than that it was canceled)
  if [ "$ann_read" = 1 ] && ! grep -qvx 'The operation was canceled\.' "$d/ann"; then
    if gh api "repos/$repo/actions/jobs/$id" > "$d/job.json" 2> "$d/err" \
        && shape=$(jq -r '"\(.conclusion) \([.steps[]? | select(.conclusion == "cancelled")] | length) \([.steps[]? | select(.conclusion == "failure")] | length)"' \
          "$d/job.json" 2>> "$d/err"); then
      if [[ "$shape" =~ ^failure\ [1-9][0-9]*\ 0$ ]]; then rm -rf "$d"; return 0; fi
    else
      echo "runner-lost: job $id: its record not read: $(head -c 200 "$d/err" | tr '\n' ' ')" >&2
    fi
  fi
  # (the log)
  if gh api --allow-escape-sequences "repos/$repo/actions/jobs/$id/logs" > "$d/log" 2> "$d/err" \
      || { grep -q 'unknown flag' "$d/err" && gh api "repos/$repo/actions/jobs/$id/logs" > "$d/log" 2> "$d/err"; }; then
    grep -q 'The runner has received a shutdown signal' "$d/log" && rc=0
  else
    echo "runner-lost: job $id: its log not read: $(head -c 200 "$d/err" | tr '\n' ' ')" >&2
  fi
  rm -rf "$d"
  return "$rc"
}
