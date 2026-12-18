#!/usr/bin/env bash
# Did the jobs a result job of ci.yml waits for pass? ci.yml's `Fast gate`, `Full tier` and `CI result` each run this with their `needs` as JSON (the
# expression toJSON(needs)), which holds each job's result and the outputs of the job `changes`, which says what this run checks. A job passes when it
# succeeded. A job may also have been skipped, but only by design: when the output of `changes` that asks for it is not `true` (a path rule, a label, a
# full run or not, a task by hand). Anything else fails: a job asked for that was skipped (its `if` was false, or a job it needs failed or was cancelled),
# cancelled, timed out, `abandoned` (a matrix of jobs where one never got a runner: release PR 896's macOS jobs, which a check for `failure` and
# `cancelled` let through), failed, or a result this script does not know.
#
#   NEEDS='<toJSON(needs)>' ci-result.sh NAME     (NAME: the job that asks, for its messages)
#   ci-result.sh --selftest                        (made-up inputs; run by ci.yml's Checks job)
#
# The table below names, for each job of ci.yml that a result job may wait for, the output of `changes` that asks for it (`-`: every run). A job a result
# job waits for that is not in the table fails the check, so that a new job is not left out of it.
set -euo pipefail

# job            the output of `changes` that asks for it
table='
changes          -
gate             -
check            checks
lint-nodefault   code
tree             checks
signoff          checks
codec            codec
engine           engine
engine-slow      engineslow
plans            plans
kernels          kernels
hip              kernels
installers       installers
site             site
site-deploy      deploy
docker           docker
cpu-pack         cpupack
sign             sign
winget           winget
ibis             ibis
fuzz-build       fuzz
fuzz             fuzz
starlings        starlings
starlings-os     starlingsos
windows-paths    winpaths
gpu              gpu
gpu-bench        gpubench
metal            metal
new-releases     nightly
mac-route        platforms
platform         platforms
msrv             full
engine-release   full
full             full
'

# check NAME: reads NEEDS; prints a line a job and exits 1 when one did not pass
check() {
  local name=$1 needs=${NEEDS:-}
  [ -n "$needs" ] || { echo "::error::$name: NEEDS is empty (pass toJSON(needs))"; return 1; }
  jq -e 'type == "object"' <<< "$needs" > /dev/null 2>&1 || { echo "::error::$name: NEEDS is not a JSON object"; return 1; }
  local changes
  changes=$(jq -r '.changes.result // "absent"' <<< "$needs")
  if [ "$changes" != success ]; then
    echo "::error::$name: the job that decides what this run checks (changes) did not pass ($changes): nothing it decided can be read"; return 1
  fi
  local bad=0 job result out want asked
  while IFS=$'\t' read -r job result; do
    out=$(awk -v j="$job" '$1 == j { print $2 }' <<< "$table")
    if [ -z "$out" ]; then
      echo "::error::$name: job $job is not in the table of .github/scripts/ci-result.sh (add it with the output of changes that asks for it)"; bad=1; continue
    fi
    if [ "$out" = - ]; then
      asked=true; why="every run"
    else
      want=$(jq -r --arg o "$out" '.changes.outputs[$o] // "absent"' <<< "$needs")
      case "$want" in
        true) asked=true; why="changes: $out=true" ;;
        false | '') asked=false; why="changes: $out=${want:-''}" ;;
        *) echo "::error::$name: changes gives no output $out (for $job): $want"; bad=1; continue ;;
      esac
    fi
    case "$asked/$result" in
      */success) echo "$job: success" ;;
      false/skipped) echo "$job: skipped by design ($why)" ;;
      true/skipped) echo "::error::$name: $job was skipped but this run asks for it ($why): a job it needs failed or was cancelled, or its condition was false"; bad=1 ;;
      *) echo "::error::$name: $job ended ${result:-with no result} ($why)"; bad=1 ;;
    esac
  done < <(jq -r 'to_entries[] | "\(.key)\t\(.value.result // "")"' <<< "$needs")
  if [ "$bad" = 0 ]; then echo "$name: every job it waits for passed, or was skipped by design"; fi
  return "$bad"
}

selftest() {
  local fails=0
  # case EXPECT DESCRIPTION NEEDS
  case_() {
    local expect=$1 what=$2 got=0
    NEEDS=$3 check selftest > /dev/null 2>&1 || got=1
    if [ "$got" = "$expect" ]; then echo "ok: $what"; else echo "FAILED: $what (exit $got, wanted $expect)"; fails=1; fi
  }
  local pr='"changes": {"result": "success", "outputs": {"checks": "true", "code": "true", "tests": "true", "codec": "true", "engine": "true", "platforms": "false", "full": "false", "site": "false", "gpu": "false"}}'
  case_ 0 "every job asked for succeeded, the rest skipped by design" \
    "{$pr, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"success\"}, \"engine\": {\"result\": \"success\"}, \"site\": {\"result\": \"skipped\"}, \"gpu\": {\"result\": \"skipped\"}}"
  case_ 0 "a pull request outside its landing batch: code changed, its builds and tests not asked for" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"true\", \"code\": \"true\", \"tests\": \"false\", \"codec\": \"false\", \"engine\": \"false\"}}, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"skipped\"}, \"engine\": {\"result\": \"skipped\"}}"
  case_ 0 "a landing batch of Starlings alone: the engine's tests not asked for (crates.sh), skipped by design" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"true\", \"code\": \"true\", \"tests\": \"true\", \"codec\": \"true\", \"engine\": \"false\", \"starlings\": \"true\"}}, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"success\"}, \"engine\": {\"result\": \"skipped\"}, \"starlings\": {\"result\": \"success\"}}"
  case_ 1 "the engine's tests asked for (crates.sh) but skipped" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"true\", \"code\": \"true\", \"tests\": \"true\", \"codec\": \"false\", \"engine\": \"true\"}}, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"skipped\"}, \"engine\": {\"result\": \"skipped\"}}"
  case_ 1 "a job asked for was cancelled" \
    "{$pr, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"success\"}, \"engine\": {\"result\": \"cancelled\"}}"
  case_ 1 "a job asked for was skipped (a job it needs failed)" \
    "{$pr, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"skipped\"}, \"engine\": {\"result\": \"success\"}}"
  case_ 1 "a matrix whose one job never got a runner (abandoned: release PR 896's macOS)" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"platforms\": \"true\", \"full\": \"true\"}}, \"gate\": {\"result\": \"success\"}, \"mac-route\": {\"result\": \"success\"}, \"platform\": {\"result\": \"abandoned\"}}"
  case_ 1 "the three systems skipped on a full run (the macOS route failed)" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"platforms\": \"true\", \"full\": \"true\"}}, \"gate\": {\"result\": \"success\"}, \"mac-route\": {\"result\": \"failure\"}, \"platform\": {\"result\": \"skipped\"}}"
  case_ 0 "the three systems skipped by design on a pull request" \
    "{$pr, \"gate\": {\"result\": \"success\"}, \"mac-route\": {\"result\": \"skipped\"}, \"platform\": {\"result\": \"skipped\"}, \"full\": {\"result\": \"skipped\"}}"
  case_ 1 "a job not asked for that ran and failed" \
    "{$pr, \"check\": {\"result\": \"success\"}, \"site\": {\"result\": \"failure\"}}"
  case_ 1 "a job that timed out, or a result never seen" \
    "{$pr, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"timed_out\"}}"
  case_ 1 "changes did not pass" \
    "{\"changes\": {\"result\": \"failure\", \"outputs\": {}}, \"check\": {\"result\": \"skipped\"}}"
  case_ 1 "changes was cancelled" \
    "{\"changes\": {\"result\": \"cancelled\"}, \"gate\": {\"result\": \"skipped\"}}"
  case_ 1 "a job missing from the table" \
    "{$pr, \"check\": {\"result\": \"success\"}, \"a-new-job\": {\"result\": \"success\"}}"
  case_ 1 "an output changes does not give" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"true\"}}, \"check\": {\"result\": \"success\"}, \"codec\": {\"result\": \"skipped\"}}"
  case_ 1 "no NEEDS at all" ""
  # (the GPU tests, two parts in gpu-tests.yml's matrix: ci.yml's `gpu` is their one result, a success only where both parts succeeded)
  local batch='"changes": {"result": "success", "outputs": {"checks": "true", "tests": "true", "codec": "true", "engine": "true", "gpu": "true"}}'
  case_ 0 "a landing batch: both parts of the GPU tests passed" \
    "{$batch, \"check\": {\"result\": \"success\"}, \"engine\": {\"result\": \"success\"}, \"gpu\": {\"result\": \"success\"}}"
  case_ 1 "a landing batch: a part of the GPU tests failed (the called workflow's result is failure)" \
    "{$batch, \"check\": {\"result\": \"success\"}, \"engine\": {\"result\": \"success\"}, \"gpu\": {\"result\": \"failure\"}}"
  case_ 0 "a task by hand: the site alone" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"false\", \"code\": \"false\", \"tests\": \"false\", \"codec\": \"false\", \"engine\": \"false\", \"site\": \"true\", \"deploy\": \"true\"}}, \"check\": {\"result\": \"skipped\"}, \"codec\": {\"result\": \"skipped\"}, \"site\": {\"result\": \"success\"}, \"site-deploy\": {\"result\": \"success\"}}"
  case_ 1 "a task by hand whose deploy was skipped" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"false\", \"site\": \"true\", \"deploy\": \"true\"}}, \"check\": {\"result\": \"skipped\"}, \"site\": {\"result\": \"success\"}, \"site-deploy\": {\"result\": \"skipped\"}}"
  # (the Metal backend's job on GitHub's macOS: asked for where the backend or what it runs changed)
  case_ 0 "a landing batch that does not reach the Metal backend: its job skipped by design" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"true\", \"tests\": \"true\", \"codec\": \"true\", \"engine\": \"true\", \"metal\": \"false\"}}, \"check\": {\"result\": \"success\"}, \"engine\": {\"result\": \"success\"}, \"metal\": {\"result\": \"skipped\"}}"
  case_ 1 "a landing batch that reaches the Metal backend, its tests failed" \
    "{\"changes\": {\"result\": \"success\", \"outputs\": {\"checks\": \"true\", \"metal\": \"true\"}}, \"check\": {\"result\": \"success\"}, \"metal\": {\"result\": \"failure\"}}"
  # (every job of ci.yml that a result job waits for is in the table)
  local wf="$(dirname "$0")/../workflows/ci.yml" missing=""
  if [ -f "$wf" ]; then
    for j in $(awk '/^  (gate|full|result):$/ { r = 1; next } /^  [A-Za-z0-9_-]+:$/ { r = 0 } r && /^    needs:/ { gsub(/[][,]/, " "); for (i = 2; i <= NF; i++) print $i }' "$wf" | sort -u); do
      awk -v j="$j" '$1 == j { f = 1 } END { exit !f }' <<< "$table" || missing="$missing $j"
    done
    if [ -n "$missing" ]; then echo "FAILED: jobs ci.yml's result jobs wait for that are not in the table:$missing"; fails=1; else echo "ok: every job ci.yml's result jobs wait for is in the table"; fi
  fi
  [ "$fails" = 0 ] && echo "ci-result.sh: the self-test passed"
  return "$fails"
}

case "${1:-}" in
  --selftest) selftest ;;
  '') echo "usage: NEEDS='<toJSON(needs)>' ci-result.sh NAME | ci-result.sh --selftest" >&2; exit 2 ;;
  *) check "$1" ;;
esac
