#!/usr/bin/env bash
# The image of the Linux CI runners (us-east-1). A machine started from Canonical's newest Ubuntu 24.04 runs image-linux.sh (what runner-linux.sh installs
# at every boot installed once, and main built for each kind of job) and stops itself; the image is made from the stopped machine; a machine is started
# from the image as a runner is (runner-linux.sh, given no job: it must reach "ready"; its runner program refuses the configuration and the machine
# ends); then the pool's variable (AWS_LINUX_X64_AMI, AWS_LINUX_ARM64_AMI) names the image, and the family's images but the newest two and the one in use are removed with
# their snapshots. Run by .github/workflows/runners.yml (its image job) nightly and by hand; by hand too (the AWS profile and gh login of the shell).
#
#   image.sh build x64|arm64     the whole of it (COMMIT: the commit of main to build, main's newest by default; SET_VARIABLE=0: the variable is left as it
#                                is; FORCE=1: build even when the newest image is of main's newest commit and under a week old)
#   image.sh trial AMI ARCH      start a machine from AMI as a runner, with no job: the seconds from its start to "ready"
#   image.sh prune ARCH          remove the family's images but the newest two and the one the pool's variable names (snapshots too)
#   image.sh list                the images of the families
#
# The machines: tagged Project=glyd-ci (the scaler's ledger counts them, at on-demand prices) and Role=image or image-trial, never Pool (the scaler leaves
# them alone); no instance role, no inbound port, IMDSv2 only; spot first in every subnet, then on-demand. The image and its snapshot: Project=glyd-ci,
# Image=glyd-ci-linux-<arch>, Commit=<main's commit>. Nothing here puts a credential on a machine or in an image.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${GITHUB_REPOSITORY:-surya-koritala/Glyd}
export AWS_DEFAULT_REGION=${AWS_REGION:-us-east-1} AWS_PAGER=""
SUBNETS=${AWS_SUBNET_IDS:-}
SG=${AWS_SG_ID:-}
MARKETS=${AWS_MARKETS:-spot on-demand}
KEEP=2
work=$(mktemp -d)
BUILDER=""
# (the machine built on never outlives this script)
trap 'if [ -n "$BUILDER" ] && [ "$(state "$BUILDER" 2> /dev/null)" != terminated ]; then aws ec2 terminate-instances --instance-ids "$BUILDER" > /dev/null || true; fi; rm -rf "$work"' EXIT

say() { echo "aws-image: $(date -u +%H:%M:%S) $*" >&2; }
die() { say "$*"; exit 1; }
gha() { if [ -n "${GH_ADMIN_TOKEN:-}" ]; then GH_TOKEN=$GH_ADMIN_TOKEN gh "$@"; else gh "$@"; fi; }
# a repository variable through the REST API (`gh variable get` is not in every gh: the PC's 2.46 has none); its error on stderr
getvar() { gha api "repos/$REPO/actions/variables/$1" --jq .value; }

arch_ok() { case ${1:-} in x64 | arm64) ;; *) die "arch is x64 or arm64" ;; esac; }
family() { echo "glyd-ci-linux-$1"; }
variable() { case $1 in x64) echo AWS_LINUX_X64_AMI ;; arm64) echo AWS_LINUX_ARM64_AMI ;; esac; }
mtype() { case $1 in x64) echo "${AWS_IMAGE_X64_TYPE:-c7i.2xlarge}" ;; arm64) echo "${AWS_IMAGE_ARM64_TYPE:-c7g.2xlarge}" ;; esac; }
canonical() { # arch -> Canonical's newest Ubuntu 24.04 for it
  local a; case $1 in x64) a=amd64 ;; arm64) a=arm64 ;; esac
  aws ec2 describe-images --owners 099720109477 --filters "Name=name,Values=ubuntu/images/hvm-ssd-gp3/ubuntu-noble-24.04-$a-server-*" Name=state,Values=available \
    --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text
}
images() { # arch -> "<id> <created> <commit>" of the family, newest first
  aws ec2 describe-images --owners self --filters "Name=tag:Image,Values=$(family "$1")" Name=tag:Project,Values=glyd-ci \
    --query 'Images[].[ImageId,CreationDate,Tags[?Key==`Commit`]|[0].Value]' --output text | sort -k2 -r
}

start() { # ami type userdata-file role disk-GB shutdown(stop|terminate) -> instance id
  local market subnet id opts
  [ -n "$SUBNETS" ] && [ -n "$SG" ] || die "AWS_SUBNET_IDS and AWS_SG_ID are needed"
  for market in $MARKETS; do
    opts=()
    [ "$market" = spot ] && opts=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
    for subnet in $SUBNETS; do
      if id=$(aws ec2 run-instances --image-id "$1" --instance-type "$2" --subnet-id "$subnet" --security-group-ids "$SG" ${opts[@]+"${opts[@]}"} \
          --instance-initiated-shutdown-behavior "$6" \
          --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$5,VolumeType=gp3,DeleteOnTermination=true}" \
          --metadata-options 'HttpTokens=required,HttpPutResponseHopLimit=1,HttpEndpoint=enabled' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=glyd-ci},{Key=Role,Value=$4},{Key=Name,Value=glyd-ci-$4},{Key=Market,Value=$market}]" \
              'ResourceType=volume,Tags=[{Key=Project,Value=glyd-ci}]' \
          --user-data "file://$3" --query 'Instances[0].InstanceId' --output text 2> "$work/run.err"); then
        say "started $id ($2, $market, $subnet) as $4"
        # (by hand with AWS_LEDGER_TSV set: the machine is added to that file, as runners.sh does: id, type, tag, start, stop, price, cost)
        if [ -n "${AWS_LEDGER_TSV:-}" ]; then printf '%s\t%s\t%s\t%s\t\t\t\n' "$id" "$2" "glyd-ci/$4" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$AWS_LEDGER_TSV"; fi
        echo "$id"; return 0
      fi
      say "$market in $subnet: $(grep -o 'An error occurred.*' "$work/run.err" | cut -c1-160)"
      # (the account's spot or on-demand vCPU quota is full: no other subnet has room either)
      if grep -qE 'MaxSpotInstanceCountExceeded|VcpuLimitExceeded' "$work/run.err"; then break; fi
    done
  done
  return 1
}
# (seconds since 1970 of an AWS time, 2026-12-08T02:23:47+00:00 or 2026-12-08T02:23:47.000Z: GNU date, or BSD date by hand on a Mac)
epoch() { local t; t=$(cut -c1-19 <<< "$1"); date -u -d "${t}Z" +%s 2> /dev/null || date -u -j -f '%Y-%m-%dT%H:%M:%S' "$t" +%s; }
state() { aws ec2 describe-instances --instance-ids "$1" --query 'Reservations[0].Instances[0].State.Name' --output text; }
console() { aws ec2 get-console-output --instance-id "$1" --latest --query Output --output text 2> /dev/null | tr -d '\r' || true; }

# A machine from AMI as a runner, with no job: runner-linux.sh as runners.sh gives it, its configuration "none" (the runner program starts, refuses it and
# exits, and the machine ends). Passes when it reaches "ready"; prints the seconds from its start to "ready".
trial() { # ami arch
  local ud="$work/trial.sh" id launch t ready="" out all="" i st
  # (the machine waits 3 minutes after its runner exits, so that its console is read before it ends; the console of a running machine can lag)
  sed -e 's|__JIT__|none|' -e "s|__NAME__|image-trial|" -e 's|__IDLE_MIN__|5|g' -e 's|__HARD_MIN__|20|g' "$here/runner-linux.sh" \
    | awk '{ print } /say "runner exited/ { print "sleep 180" }' > "$ud"
  id=$(start "$1" "$(mtype "$2")" "$ud" image-trial 80 terminate) || die "no machine for the trial"
  launch=$(aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].LaunchTime' --output text)
  for i in $(seq 60); do
    sleep 10
    st=$(state "$id")
    out=$(console "$id")
    all=$(printf '%s\n%s\n' "$all" "$(grep -aE '^glyd-runner:' <<< "$out" || true)" | awk 'NF && !seen[$0]++')
    t=$(grep -aoE 'glyd-runner: [0-9:]{8} ready' <<< "$all" | head -1 | cut -d' ' -f2 || true)
    [ -n "$t" ] && [ -z "$ready" ] && ready=$t
    if grep -aqE 'glyd-runner: [0-9:]{8} (runner exited|setup FAILED)' <<< "$all"; then break; fi
    case $st in shutting-down|terminated) break ;; esac
  done
  # (and the console as EC2 kept it, once more, for a line the polls missed)
  all=$(printf '%s\n%s\n' "$all" "$(aws ec2 get-console-output --instance-id "$id" --query Output --output text 2> /dev/null | tr -d '\r' | grep -aE '^glyd-runner:' || true)" | awk 'NF && !seen[$0]++')
  out=$all
  sed 's/^/  /' <<< "$all" >&2 || true
  [ "$(state "$id")" = terminated ] || aws ec2 terminate-instances --instance-ids "$id" > /dev/null
  [ -n "$ready" ] || die "trial: $id did not reach ready"
  # (the runner program refuses the configuration and exits, healthy or not; an arm64 machine's console can drop that line: said, not required)
  grep -aqE 'glyd-runner: [0-9:]{8} runner exited' <<< "$out" || say "trial: the console did not show the runner program's exit"
  # (the line's time on the start's date: a negative answer says the trial crossed midnight)
  echo $(( $(epoch "${launch%%T*}T$ready") - $(epoch "$launch") ))
}

prune() { # arch
  local var inuse n=0 id created commit snaps
  var=$(variable "$1")
  # (the image in use is never removed: when the variable cannot be read, nothing is; not set, none is in use)
  inuse=$(getvar "$var" 2> "$work/var.err") || { grep -q 'HTTP 404' "$work/var.err" || die "$var not read ($(tail -1 "$work/var.err")): no image removed"; inuse=""; }
  while read -r id created commit; do
    [ -n "$id" ] || continue
    n=$((n + 1))
    if [ "$n" -le "$KEEP" ] || [ "$id" = "$inuse" ]; then continue; fi
    snaps=$(aws ec2 describe-images --image-ids "$id" --query 'Images[0].BlockDeviceMappings[].Ebs.SnapshotId' --output text)
    aws ec2 deregister-image --image-id "$id" > /dev/null
    for s in $snaps; do aws ec2 delete-snapshot --snapshot-id "$s" > /dev/null; done
    say "removed $id ($created, main at ${commit:0:10}) and its snapshots $snaps"
  done < <(images "$1")
}

build() { # arch
  local arch=$1 commit base ud id i out st name ami secs newest
  commit=${COMMIT:-$(git ls-remote "https://github.com/$REPO.git" refs/heads/main | cut -f1)}
  [ ${#commit} = 40 ] || die "no commit of main"
  newest=$(images "$arch" | head -1)
  if [ "${FORCE:-0}" != 1 ] && [ "$(cut -f3 <<< "$newest" | tr -d ' ')" = "$commit" ] \
      && [ $(( $(date +%s) - $(epoch "$(cut -f2 <<< "$newest")") )) -lt 604800 ]; then
    say "the newest image, $(cut -f1 <<< "$newest"), is of main at ${commit:0:10} and under a week old: nothing to build"; return 0
  fi
  base=$(canonical "$arch")
  say "building $(family "$arch") from $base, main at ${commit:0:10}"
  ud="$work/image.sh"
  awk -v f="$here/warm-target.sh" '$0 == "__WARM_TARGET_SH__" { while ((getline l < f) > 0) print l; next } { print }' "$here/image-linux.sh" \
    | sed -e "s|__COMMIT__|$commit|g" -e "s|__REPO__|https://github.com/$REPO.git|g" -e 's|__HARD_MIN__|150|g' > "$ud"
  [ "$(wc -c < "$ud")" -lt 16000 ] || die "the user data is over EC2's 16 KB"
  id=$(start "$base" "$(mtype "$arch")" "$ud" image "${AWS_IMAGE_DISK:-50}" terminate) || die "no machine to build on"
  BUILDER=$id
  # (the console's last lines every minute until "done"; a failure ends the machine, and so do 150 minutes)
  for i in $(seq 160); do
    sleep 60
    st=$(state "$id")
    out=$(console "$id")
    # (every line seen, kept: the console of a machine that has ended may be an older copy)
    grep -aE '^glyd-image:' <<< "$out" | cat "$work/progress" - 2> /dev/null | awk '!seen[$0]++' > "$work/progress.new" || true
    mv "$work/progress.new" "$work/progress"
    [ "$((i % 5))" = 1 ] && say "$st: $(tail -1 "$work/progress")"
    if [ "$st" != running ] || grep -qE '^glyd-image: [0-9:]{8} (done|FAILED)' "$work/progress"; then break; fi
  done
  sed 's/^/  /' "$work/progress" >&2
  if [ "$st" != running ] || ! grep -qE '^glyd-image: [0-9:]{8} done' "$work/progress"; then
    # (a spot machine taken back mid-build: once more, from the start, on-demand first)
    if [ "$(aws ec2 describe-instances --instance-ids "$id" --query 'Reservations[0].Instances[0].StateReason.Code' --output text)" = Server.SpotInstanceTermination ] \
        && [ "${RETRIED:-0}" = 0 ]; then
      say "the spot machine $id was taken back: building again on-demand"
      rm -f "$work/progress"; BUILDER=""
      RETRIED=1 MARKETS="on-demand spot" build "$arch"; return
    fi
    die "the build on $id did not finish ($st)"
  fi
  # (EC2 shuts the machine down for the snapshot and boots it again, and it ends itself at that boot)
  name="$(family "$arch")-$(date -u +%Y%m%d-%H%M)-${commit:0:8}"
  ami=$(aws ec2 create-image --instance-id "$id" --name "$name" --description "Glyd CI runner, Linux $arch: main at $commit, built for its jobs" \
    --tag-specifications "ResourceType=image,Tags=[{Key=Project,Value=glyd-ci},{Key=Image,Value=$(family "$arch")},{Key=Commit,Value=$commit},{Key=Base,Value=$base}]" \
        "ResourceType=snapshot,Tags=[{Key=Project,Value=glyd-ci},{Key=Image,Value=$(family "$arch")},{Key=Commit,Value=$commit}]" \
    --query ImageId --output text)
  say "image $ami ($name): waiting for it to be available"
  for i in $(seq 120); do
    sleep 30
    st=$(aws ec2 describe-images --image-ids "$ami" --query 'Images[0].State' --output text)
    [ "$st" = pending ] || break
  done
  [ "$st" = available ] || die "image $ami is $st"
  say "image $ami available; a trial start"
  secs=$(trial "$ami" "$arch") || die "image $ami failed its trial; the variable is left as it is"
  say "trial: ready ${secs} s after its start"
  if [ "${SET_VARIABLE:-1}" = 1 ]; then
    say "$(variable "$arch"): $(getvar "$(variable "$arch")" || echo unset) -> $ami"
    if [ "${DRY_RUN:-0}" != 1 ]; then gha variable set "$(variable "$arch")" -R "$REPO" --body "$ami" > /dev/null; fi
    prune "$arch"
  fi
  echo "$ami"
}

case "${1:-}" in
  build) arch_ok "${2:-}"; build "$2" ;;
  trial) [ -n "${2:-}" ] || die "trial AMI ARCH"; arch_ok "${3:-}"; trial "$2" "$3" ;;
  prune) arch_ok "${2:-}"; prune "$2" ;;
  list) for a in x64 arm64; do echo "$(family "$a") ($(variable "$a")=$(getvar "$(variable "$a")" 2> /dev/null || echo unset)):"; images "$a" | sed 's/^/  /'; done ;;
  *) sed -n '2,18p' "$0"; exit 2 ;;
esac
