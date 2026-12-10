# shellcheck shell=bash
# Sourced by .github/scripts/main-checks.sh and .github/scripts/aws/runners.sh: whether a job died with its runner, not of its own work. A machine that
# shut down or was taken back mid-job (AWS reclaiming a spot machine, a machine stopped under a job) ends the job `failure`, the step it was on
# `cancelled`, with "The runner has received a shutdown signal" in the job's log; where the machine went at once, the job's annotation says the runner
# "lost communication with the server". Such a job is run again once by the scaler (aws/runners.sh: `lost`, and `reclaim` for a spot machine), and
# never opens the rolling issue "Main: slow checks failing" by itself.
#
#   died_with_runner OWNER/REPO JOB_ID     status 0 where the job died with its runner
died_with_runner() {
  local repo=$1 id=$2
  if gh api "repos/$repo/check-runs/$id/annotations" --jq '.[].message' 2> /dev/null | grep -qE 'lost communication with the server|received a shutdown signal'; then
    return 0
  fi
  gh api "repos/$repo/actions/jobs/$id/logs" 2> /dev/null | grep -q 'The runner has received a shutdown signal'
}
