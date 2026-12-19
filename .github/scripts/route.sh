#!/usr/bin/env bash
# Where a run's jobs go while AWS_CI is not `on` (`off`, `capped`, unset): the PC when it is there and free, else GitHub's own runners, never a label no
# machine has. Decided once, at the run's start, by ci.yml's job `changes` (as mac-route decides the Mac's), from the runners online then:
#   light  the seconds-long jobs and Checks: the PC's light runners (ci-light) when one is online; GitHub's ubuntu-latest otherwise
#   cpu    the builds and tests: CI_RUNNER's runners (the PC's CPU runners) when at least $MIN_IDLE of them are online and idle; ubuntu-latest otherwise
#          (a PC that is off, in Windows, or busy with another run's builds: a wave behind another run costs about what GitHub's runners do)
#   build  Checks, its lint beside it and the site: as light on the PC; as cpu on the AWS CPU machines
# AWS_RUNNERS set (the project's AWS CPU machines, handoff's start-cpu.sh: several runners on one large machine, labels glyd-aws-heavy and glyd-aws-light):
# where one of glyd-aws-heavy is online, light, cpu and build go there, before and instead of the PC's route.
# Each is a runs-on as JSON (`["self-hosted","ci-light"]`, `"ubuntu-latest"`). A fork's pull request, an unset CI_RUNNER, no token that may list the
# runners (an empty list), or a list that cannot be read: GitHub's for both. While AWS_CI is `on` the jobs keep their AWS routes and this is not read.
#   route.sh decide     env FORK, CI_RUNNER, RUNNERS=<file>: the runners as GitHub's API lists them, read by the workflow before its checkout (this file
#                       is the pull request's own and never runs with a token). Prints `light=...` and `cpu=...` (for $GITHUB_OUTPUT) and a line on
#                       stderr that says why. Never fails.
#   route.sh selftest   made-up runner lists; and ci.yml's every AWS label (aws-*, ci-cpu) is behind `vars.AWS_CI == 'on' &&`, so that AWS_CI=off
#                       queues no job for a label only an AWS machine has. Run by ci.yml's Checks job.
set -uo pipefail
MIN_IDLE=${MIN_IDLE:-2}
GH='"ubuntu-latest"'
LIGHT='["self-hosted","ci-light"]'

decide() {
  local list want light=$GH cpu=$GH build="" why nl idle up aws
  if [ "${FORK:-false}" = false ] && [ -n "${AWS_RUNNERS:-}" ] && [ -n "${RUNNERS:-}" ] && list=$(cat "$RUNNERS" 2> /dev/null) && \
     aws=$(jq '[.runners[]? | select(.status == "online" and ([.labels[].name] | index("glyd-aws-heavy")))] | length' <<< "$list" 2> /dev/null) && [ "${aws:-0}" -gt 0 ]; then
    light='["self-hosted","glyd-aws-light"]'; cpu='["self-hosted","glyd-aws-heavy"]'; build=$cpu
    why="AWS_RUNNERS: $aws runners of the AWS CPU machines online"
    # (main's runs (a push, a timer, by hand) on the second machine alone where it is up (its runners carry glyd-aws-after too): its slow checks then never
    # share a machine with a landing batch's gate; a batch may still use the second machine's runners when the first's are all busy)
    if [ "${EVENT:-}" != pull_request ] && [ "${EVENT:-}" != merge_group ] && \
       [ "$(jq '[.runners[]? | select(.status == "online" and ([.labels[].name] | index("glyd-aws-after")))] | length' <<< "$list" 2> /dev/null || echo 0)" -gt 0 ]; then
      cpu='["self-hosted","glyd-aws-after"]'; build=$cpu; why="$why; main's run on the second machine (glyd-aws-after)"
    fi
  elif [ "${FORK:-false}" != false ]; then why="a fork's pull request: GitHub's"
  elif [ -z "${CI_RUNNER:-}" ]; then why="CI_RUNNER is not set: GitHub's"
  elif ! want=$(jq -ce 'select(type == "array" and length > 0 and all(.[]; type == "string")) | map(ascii_downcase)' <<< "$CI_RUNNER" 2> /dev/null); then
    why="CI_RUNNER is not a list of labels: GitHub's"
  else
    list=""; [ -z "${RUNNERS:-}" ] || list=$(cat "$RUNNERS" 2> /dev/null) || list=""
    if [ -z "$list" ] || ! jq -e '.runners | type == "array"' <<< "$list" > /dev/null 2>&1; then
      why="the runners could not be listed: GitHub's"
    else
      nl=$(jq '[.runners[] | select(.status == "online" and ([.labels[].name | ascii_downcase] | index("ci-light")))] | length' <<< "$list")
      read -r up idle < <(jq -r --argjson want "$want" '[.runners[] | select(.status == "online" and ($want - [.labels[].name | ascii_downcase] | length) == 0)]
        | "\(length) \(map(select(.busy | not)) | length)"' <<< "$list")
      [ "$nl" -gt 0 ] && light=$LIGHT
      [ "$idle" -ge "$MIN_IDLE" ] && cpu=$CI_RUNNER
      why="light runners online: $nl; CPU runners online: $up, idle: $idle (the PC's builds at $MIN_IDLE idle)"
    fi
  fi
  echo "light=$(jq -c . <<< "$light")"
  echo "cpu=$(jq -c . <<< "$cpu")"
  echo "build=$(jq -c . <<< "${build:-$light}")"
  # (the kernels' compile (a CUDA container) and Starlings (the PC's systemd): the PC's route, GitHub's while the AWS CPU machines take the run)
  if [ -n "$build" ]; then echo "pccpu=$GH"; else echo "pccpu=$(jq -c . <<< "$cpu")"; fi
  echo "route: light $light, cpu $cpu ($why)" >&2
}

selftest() {
  local t pc='["self-hosted","glyd-pc","cpu"]' fail=0
  t=$(mktemp -d); trap 'rm -rf "$t"' RETURN
  r() { jq -n --arg s "$1" --argjson b "$2" --arg n "$3" '{name: $n, status: $s, busy: $b, labels: ($ARGS.positional | map({name: .}))}' --args "${@:4}"; }
  {
    r online false light-1 self-hosted Linux X64 ci-light aws-linux-x64
    r online false cpu-1 self-hosted Linux glyd-pc cpu ci-cpu
    r online false cpu-2 self-hosted Linux glyd-pc CPU ci-cpu
    r online true cpu-3 self-hosted Linux glyd-pc cpu ci-cpu
  } | jq -s '{runners: .}' > "$t/free"
  jq '.runners |= map(if .name == "cpu-2" then .busy = true else . end)' "$t/free" > "$t/busy"
  jq '.runners |= map(.status = "offline")' "$t/free" > "$t/off"
  jq '.runners |= map(select(.name | startswith("cpu")))' "$t/free" > "$t/nolight"
  echo '{"message": "Bad credentials"}' > "$t/refused"
  check() { # case, env..., expected light, expected cpu
    local name=$1 el=${*: -2:1} ec=${*: -1} out
    out=$(env "${@:2:$#-3}" bash "$0" decide 2> /dev/null | head -2)
    if [ "$out" != "light=$el"$'\n'"cpu=$ec" ]; then echo "route selftest: $name: got $(tr '\n' ' ' <<< "$out")wanted light=$el cpu=$ec"; fail=1; fi
  }
  check "the PC on and free" FORK=false CI_RUNNER="$pc" RUNNERS="$t/free" "$LIGHT" "$pc"
  check "the PC busy (one idle)" FORK=false CI_RUNNER="$pc" RUNNERS="$t/busy" "$LIGHT" "$GH"
  check "the PC off" FORK=false CI_RUNNER="$pc" RUNNERS="$t/off" "$GH" "$GH"
  check "no light runner" FORK=false CI_RUNNER="$pc" RUNNERS="$t/nolight" "$GH" "$pc"
  check "the list refused" FORK=false CI_RUNNER="$pc" RUNNERS="$t/refused" "$GH" "$GH"
  check "no list" FORK=false CI_RUNNER="$pc" RUNNERS= "$GH" "$GH"
  : > "$t/empty"; check "an empty list (no token)" FORK=false CI_RUNNER="$pc" RUNNERS="$t/empty" "$GH" "$GH"
  check "a fork" FORK=true CI_RUNNER="$pc" RUNNERS="$t/free" "$GH" "$GH"
  check "CI_RUNNER unset" FORK=false CI_RUNNER= RUNNERS="$t/free" "$GH" "$GH"
  check "CI_RUNNER not a list" FORK=false CI_RUNNER=glyd-pc RUNNERS="$t/free" "$GH" "$GH"
  check "three idle wanted" FORK=false CI_RUNNER="$pc" RUNNERS="$t/free" MIN_IDLE=3 "$LIGHT" "$GH"
  # (the AWS CPU machines: online, they take all; a fork never; offline, or AWS_RUNNERS unset, the PC's route or GitHub's)
  local AH='["self-hosted","glyd-aws-heavy"]' AL='["self-hosted","glyd-aws-light"]'
  { jq '.runners[]' "$t/free"; r online true aws-glyd-cpu-1-heavy-1 self-hosted Linux X64 glyd-aws-heavy; r online false aws-glyd-cpu-1-light-1 self-hosted Linux X64 glyd-aws-light; } | jq -s '{runners: .}' > "$t/aws"
  jq '.runners |= map(if (.name | startswith("aws-glyd")) then .status = "offline" else . end)' "$t/aws" > "$t/awsoff"
  check "AWS machines online" FORK=false CI_RUNNER= AWS_RUNNERS=on RUNNERS="$t/aws" "$AL" "$AH"
  check "AWS machines online, the PC too" FORK=false CI_RUNNER="$pc" AWS_RUNNERS=on RUNNERS="$t/aws" "$AL" "$AH"
  check "AWS machines online, a fork" FORK=true CI_RUNNER= AWS_RUNNERS=on RUNNERS="$t/aws" "$GH" "$GH"
  check "AWS machines offline" FORK=false CI_RUNNER= AWS_RUNNERS=on RUNNERS="$t/awsoff" "$GH" "$GH"
  check "AWS machines online, AWS_RUNNERS unset" FORK=false CI_RUNNER= AWS_RUNNERS= RUNNERS="$t/aws" "$GH" "$GH"
  local AA='["self-hosted","glyd-aws-after"]'
  { jq '.runners[]' "$t/aws"; r online false aws-glyd-cpu-2-heavy-1 self-hosted Linux X64 glyd-aws-heavy glyd-aws-after; } | jq -s '{runners: .}' > "$t/aws2"
  check "two AWS machines, a push to main: the second" FORK=false AWS_RUNNERS=on EVENT=push RUNNERS="$t/aws2" "$AL" "$AA"
  check "two AWS machines, a landing batch: any" FORK=false AWS_RUNNERS=on EVENT=pull_request RUNNERS="$t/aws2" "$AL" "$AH"
  check "one AWS machine, a push to main: it" FORK=false AWS_RUNNERS=on EVENT=push RUNNERS="$t/aws" "$AL" "$AH"
  b=$(FORK=false AWS_RUNNERS=on RUNNERS="$t/aws" bash "$0" decide 2> /dev/null | sed -n 's/^build=//p')
  [ "$b" = "$AH" ] || { echo "route selftest: on AWS, build is $b, not the heavy runners"; fail=1; }
  b=$(FORK=false CI_RUNNER="$pc" RUNNERS="$t/free" bash "$0" decide 2> /dev/null | sed -n 's/^build=//p')
  [ "$b" = "$LIGHT" ] || { echo "route selftest: on the PC, build is $b, not the light runners"; fail=1; }
  # (ci.yml: a label only AWS machines carry, or the PC's ci-cpu that the AWS pool shares, is named only behind AWS_CI == 'on')
  local f="${CI_YML:-$(dirname "$0")/../workflows/ci.yml}" bad
  bad=$(grep -nE '"(aws-[a-z0-9-]+|ci-cpu)"' "$f" | grep -v "vars.AWS_CI == 'on' && '\[\"self-hosted\",\"\(aws-[a-z0-9-]*\|ci-cpu\)\"\]'" | grep -v "vars.AWS_PLATFORMS == 'on' && fromJSON('\[\"self-hosted\",\"aws-windows-x64\"\]')" | grep -vE '^[0-9]+: *(#|pool: )' || true)
  # (the platform matrix's `pool:` values are read only through `matrix.pool && (vars.AWS_CI == 'on' || vars.AWS_PLATFORMS == 'on')`: the Windows
  # and aarch64 pools alone are on with AWS_PLATFORMS, started by hand-run keepers while the scaler is off)
  grep -q "matrix.pool && (vars.AWS_CI == 'on' || vars.AWS_PLATFORMS == 'on')" "$f" || bad="$bad platform: its pools are not behind vars.AWS_CI == 'on' or vars.AWS_PLATFORMS == 'on'"
  if [ -n "$bad" ]; then echo "route selftest: $f names an AWS label outside vars.AWS_CI == 'on' &&:"; echo "$bad"; fail=1; fi
  [ "$fail" = 0 ] && echo "route: every case routes as it should, and ci.yml names AWS labels only while AWS_CI is on"
  return "$fail"
}

case "${1:-}" in
  decide) decide ;;
  selftest) selftest ;;
  *) echo "usage: route.sh decide|selftest" >&2; exit 2 ;;
esac
