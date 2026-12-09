#!/usr/bin/env bash
# CI runner pools on AWS (us-east-1): a machine is started for each job queued for a pool; it runs that one job and ends, or ends after 10 minutes with no job,
# or 6 hours after it starts. Run by .github/workflows/aws-runners.yml; by hand too (it then uses the AWS profile and gh login of the shell).
#
#   runners.sh tick             one pass: count the spend, set AWS_CI, start runners for queued jobs, tidy up
#   runners.sh loop [SECONDS]   a pass a minute while a run is in progress, for at most SECONDS (default 540); one pass when nothing runs (AWS_LOOP_IDLE=1:
#                               a pass a minute for SECONDS whatever runs)
#   runners.sh launch POOL      start one runner of POOL now (the spend cap still applies)
#   runners.sh status           the pools, their runners and machines, and the spend
#   runners.sh selftest         the fork filter and the cap on made-up data (no AWS, no GitHub)
#   DRY_RUN=1 ...               decide and print, change nothing (no machine started or ended, no variable written)
#
# Pools (the label a job asks for: runs-on ["self-hosted","<label>"]):
#   aws-linux-x64    c7i.2xlarge  image.sh's CI image   runner-linux.sh  the seconds-long Linux jobs (the PC's light runners carry the label too)
#   aws-ci-cpu       c7i.2xlarge  image.sh's CI image   runner-linux.sh  the PC's heavy jobs, label `ci-cpu` (below)
#   aws-linux-arm64  c7g.2xlarge  image.sh's CI image   runner-linux.sh  the aarch64 platform jobs
#   aws-windows-x64  c7i.2xlarge  windows-image.ps1's   runner-windows.ps1
# (runner-linux.sh works on Canonical's plain Ubuntu 24.04 too: it installs at boot what the image has.)
# The aws-ci-cpu runners carry `ci-cpu` (and only it), the label the PC's CPU runners carry too: a job sent there (CI_POOL_RUNNER: the build and test
# jobs, Minimum Rust version among them) goes to whichever is free, and a machine is started for it only when it has waited AWS_OVERFLOW_AFTER seconds
# (120), so the PC, which costs nothing, takes it first when it can; a seconds-long job never takes such a machine. (An overflow job on the project's CI
# image (image.sh, nightly) starts from the image's build of main, as a PC job starts from its kept one; on Canonical's plain image it builds from
# nothing: the engine's took 27 minutes there against 13 on the PC.)
# Spot first in every subnet, then on-demand. Each machine runs ONE job: its runner is registered just in time (generate-jitconfig: a one-use configuration,
# no registration token on the machine), the job runs as an unprivileged user that cannot reach the instance metadata service, and the machine ends after
# the job. No inbound port, no instance role, IMDSv2 only, its disk deleted with it, tagged Project=glyd-ci, Pool=<pool> and Runner=<runner name>. At most
# AWS_MAX_MACHINES CPU machines at once (12), AWS_MAX_POOL of a pool (8); a launch the account's vCPU quota refuses (Starlings may hold 64 of its 96
# on-demand vCPU) is not a failure: the job waits for a machine to end. Only this repository's own runs are served: a fork's pull request is never given a machine (and its jobs never ask
# for one: the workflows send them to GitHub's runners).
#
# The spend caps (the owner's: $600 a month for ALL of Glyd's AWS use, untagged spend included (Starlings, in the same account, has a budget of
# its own: its machines, named or tagged starlings-*, are counted apart and not in the cap); of it $350 for CI, the machines tagged Project=glyd-ci, GPU
# runners included; and $25 a day for CI). The ledger (repository variable AWS_CI_LEDGER) counts every running machine of the account in the region, by its Project tag, at
# its on-demand price (spot costs less: the ledger errs high) plus 2 cents an hour for its disk and address, and the rest of the account's spend at the
# hourly rate Cost Explorer last gave for it; Cost Explorer itself (asked every 6 hours: each request costs a cent) gives each past day of the whole
# account, which it has in full a day or so later: a day of the whole account counts at the higher of the two. (CI's own share is the ledger's: Cost
# Explorer does not split by tag.) The ledger's `state` is the one truth; AWS_CI, which the workflows read, follows it (at once on a change, and
# again with every write of the ledger, every 5 minutes):
#   on        the pools (each pool also needs its variable: LINUX_X64_RUNNER, LINUX_ARM64_RUNNER, WINDOWS_RUNNER; the PC's overflow CI_POOL_RUNNER)
#   capped    within $20 of AWS_CAP_MONTH (600, Glyd), $15 of AWS_CAP_CI_MONTH (350, CI) or $3 of AWS_CAP_DAY (25, CI today): new jobs go to
#             GitHub's runners (the PC's to the PC); jobs already queued for a pool still get a machine until one more hour of it would pass a cap
#   fallback  no machine could be started (capacity, quota, an AWS error) for 10 minutes: GitHub's runners for 30 minutes, then the pools again
# A job left queued for a pool that gets no machine (a cap reached, no capacity) is cancelled with its run and the run's failed jobs run again, on
# GitHub's runners: CI does not stop for the cap.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=${GITHUB_REPOSITORY:-surya-koritala/Glyd}
export AWS_DEFAULT_REGION=${AWS_REGION:-us-east-1}
CAP_MONTH=${AWS_CAP_MONTH:-600}
CAP_CI=${AWS_CAP_CI_MONTH:-350}
CAP_DAY=${AWS_CAP_DAY:-25}
MAX_CPU=${AWS_MAX_MACHINES:-12}
MAX_POOL=${AWS_MAX_POOL:-8}
IDLE_MIN=${IDLE_MIN:-10}
OVERFLOW_AFTER=${AWS_OVERFLOW_AFTER:-120}
MARKETS=${AWS_MARKETS:-spot on-demand}  # ("on-demand" alone: no spot machine, which AWS may take back mid-job)
# (the account's spot quota for these types is 32 vCPU, shared with the project's other machines: CI holds at most AWS_SPOT_MAX spot machines, 3 = 24 vCPU)
SPOT_MAX=${AWS_SPOT_MAX:-3}
LEDGER_VAR=${AWS_LEDGER_VAR:-AWS_CI_LEDGER}  # (another name for a test: a made-up ledger beside the real one)
HARD_MIN=${HARD_MIN:-360}
DRY=${DRY_RUN:-0}
# (Windows and arm first: the x86_64 pool also takes the PC's overflow, which the PC can run when a machine is short)
POOLS=${AWS_POOLS:-"aws-windows-x64 aws-linux-arm64 aws-ci-cpu aws-linux-x64"}
SUBNETS=${AWS_SUBNET_IDS:-}
SG=${AWS_SG_ID:-}
NOW=$(date +%s)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

say() { echo "aws-runners: $*" >&2; }
# gh as the token that may register runners and write variables (GH_ADMIN_TOKEN in the workflow; the shell's own login by hand)
gha() { if [ -n "${GH_ADMIN_TOKEN:-}" ]; then GH_TOKEN=$GH_ADMIN_TOKEN gh "$@"; else gh "$@"; fi; }
setvar() { # name value
  if [ "$DRY" = 1 ]; then say "(dry run) would set $1=$(echo "$2" | cut -c1-160)"; return 0; fi
  gha variable set "$1" -R "$REPO" --body "$2" > /dev/null
}

pool_type() {
  case $1 in
    aws-linux-x64) echo "${AWS_LINUX_X64_TYPE:-c7i.2xlarge}" ;;
    # (AWS_CI_CPU_TYPE: c8a.2xlarge ran the engine's tests in 497 s and its plans test in 342 s, against 641-696 s and 490-541 s on c7i.2xlarge and
    # 305 s and 364 s on the PC (2026-12-08); the CI role must allow the type)
    aws-ci-cpu) echo "${AWS_CI_CPU_TYPE:-c7i.2xlarge}" ;;
    aws-linux-arm64) echo "${AWS_LINUX_ARM64_TYPE:-c7g.2xlarge}" ;;
    aws-windows-x64) echo "${AWS_WINDOWS_X64_TYPE:-c7i.2xlarge}" ;;
  esac
}
pool_ami() {
  case $1 in
    aws-linux-x64 | aws-ci-cpu) echo "${AWS_LINUX_X64_AMI:-}" ;;
    aws-linux-arm64) echo "${AWS_LINUX_ARM64_AMI:-}" ;;
    aws-windows-x64) echo "${AWS_WINDOWS_AMI:-}" ;;
  esac
}
pool_os() { case $1 in aws-windows-*) echo windows ;; *) echo linux ;; esac; }

# On-demand prices, us-east-1, dollars an hour (Windows with its licence). A type not listed counts as $4 an hour.
PRICES='{"c7i.large":0.08925,"c7i.xlarge":0.1785,"c7i.2xlarge":0.357,"c7i.4xlarge":0.714,"c7i.8xlarge":1.428,"c7i.16xlarge":2.856,
"c7g.xlarge":0.1445,"c7g.2xlarge":0.289,"c7g.4xlarge":0.578,"m7i.2xlarge":0.4032,"m7g.2xlarge":0.3264,"c7a.2xlarge":0.41056,
"c8a.2xlarge":0.43108,"c8a.4xlarge":0.86216,"c8i.2xlarge":0.37484,"c8i.4xlarge":0.74968,
"t3.micro":0.0104,"t3.small":0.0208,"t3.medium":0.0416,"t3.large":0.0832,"t3.xlarge":0.1664,
"g6.xlarge":0.8048,"g6.2xlarge":0.9776,"g6.4xlarge":1.3232,"g6.12xlarge":4.6016,"g6e.xlarge":1.861,"g6e.2xlarge":2.24208,"g5.xlarge":1.006,"g4dn.xlarge":0.526,
"c7i.xlarge/windows":0.3625,"c7i.2xlarge/windows":0.725,"c7i.4xlarge/windows":1.45,"m7i.2xlarge/windows":0.7712}'
price() { # type os
  local k=$1
  if [ "$2" = windows ]; then k="$1/windows"; fi
  jq -nr --argjson p "$PRICES" --arg k "$k" '($p[$k] // 4) + 0.02'
}

# Every machine of the account in the region that is not ended: id, type, windows or not, state, start, pool
instances() {
  aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running,stopping,shutting-down,stopped \
    --query 'Reservations[].Instances[].{id:InstanceId,type:InstanceType,os:Platform,state:State.Name,launch:LaunchTime,pool:Tags[?Key==`Pool`]|[0].Value,runner:Tags[?Key==`Runner`]|[0].Value,project:Tags[?Key==`Project`]|[0].Value,name:Tags[?Key==`Name`]|[0].Value}' \
    --output json | jq --argjson p "$PRICES" '[.[] | .launch = (.launch | sub("\\.[0-9]+"; "") | sub("\\+00:00$"; "Z") | fromdateiso8601)
      | .os = (if .os == "windows" then "windows" else "linux" end)
      | .rate = (($p[.type + (if .os == "windows" then "/windows" else "" end)] // 4) + 0.02)
      | .project = (if ((.name // "") | startswith("starlings")) or ((.project // "") | startswith("starlings")) then "starlings" else (.project // "untagged") end)]'
}

# Cost Explorer, every 6 hours: each day of the month (every charge but credits and refunds: what credits pay counts too, and the support plan's monthly
# fee) and the hourly rate of what is neither EC2 compute nor a fixed fee (disks of stopped machines, snapshots, addresses), from the days before yesterday.
cost_explorer() { # ledger file -> ledger file
  local at start end
  at=$(jq -r '.ce.at // 0' "$1")
  if [ $((NOW - at)) -lt 21600 ]; then return 0; fi
  start=$(jq -nr --argjson t "$NOW" '$t | strftime("%Y-%m-01")')
  end=$(jq -nr --argjson t "$NOW" '$t + 86400 | strftime("%Y-%m-%d")')
  if ! aws ce get-cost-and-usage --time-period "Start=$start,End=$end" --granularity DAILY --metrics UnblendedCost \
      --filter '{"Not":{"Dimensions":{"Key":"RECORD_TYPE","Values":["Credit","Refund"]}}}' --group-by Type=DIMENSION,Key=SERVICE Type=TAG,Key=Project \
      --output json > "$work/ce.json" 2> "$work/ce.err"; then
    say "Cost Explorer: $(tail -1 "$work/ce.err")"; return 0
  fi
  # (Cost Explorer has the whole account; Glyd's day is the account's less Starlings', the higher of what Cost Explorer tags as Starlings and what the
  # ledger counted for Starlings' machines (.tags) or was found for them before the ledger (.starlings_days); untagged spend stays Glyd's)
  jq --argjson now "$NOW" --slurpfile ce "$work/ce.json" '
    . as $L
    | ($ce[0].ResultsByTime | map({d: .TimePeriod.Start,
       total: ([.Groups[].Metrics.UnblendedCost.Amount | tonumber] | add // 0),
       starl: ([.Groups[] | select(.Keys[1] | test("^Project\\$starlings")) | .Metrics.UnblendedCost.Amount | tonumber] | add // 0),
       compute: ([.Groups[] | select(.Keys[0] == "Amazon Elastic Compute Cloud - Compute") | .Metrics.UnblendedCost.Amount | tonumber] | add // 0),
       fixed: ([.Groups[] | select(.Keys[0] | test("Support|Tax")) | .Metrics.UnblendedCost.Amount | tonumber] | add // 0)})) as $days
    | ($now - 2 * 86400 | strftime("%Y-%m-%d")) as $cut
    | ([$days[] | select(.d < $cut)]) as $full
    | .ce = {at: $now, account: ($days | map({(.d): .total}) | add // {}),
             days: ($days | map(. as $x | {(.d): ([$x.total - ([$x.starl, ($L.tags[$x.d].starlings // 0), ($L.starlings_days[$x.d] // 0)] | max), 0] | max)}) | add // {}),
             other_h: (if ($full | length) > 0 then (([$full[] | .total - .compute - .fixed] | add) / (24 * ($full | length))) else 0.05 end)}' \
    "$1" > "$1.new" && mv "$1.new" "$1"
}

# The ledger: what ran since the last pass, by UTC day. A machine gone since then counts to now (it ended in between: the ledger errs high).
ledger_update() { # ledger file, instances file -> ledger file
  jq --argjson now "$NOW" --slurpfile inst "$2" '
    def day(t): t | strftime("%Y-%m-%d");
    # (.days: Glyd, in the cap; Starlings is a budget of its own: in .tags only)
    def add(d; tag; usd): (if tag == "starlings" then . else .days[d] = ((.days[d] // 0) + usd) end) | .tags[d][tag] = ((.tags[d][tag] // 0) + usd);
    def charge(a; b; r; tag): if b <= a then . else ((a - (a % 86400)) + 86400) as $next
      | if b <= $next then add(day(a); tag; (b - a) / 3600 * r) else add(day(a); tag; ($next - a) / 3600 * r) | charge($next; b; r; tag) end end;
    (.tick // $now) as $last
    | ([$inst[0][] | select(.state == "pending" or .state == "running")]) as $up
    | reduce $up[] as $i (.; charge([$i.launch, $last] | max; $now; $i.rate; $i.project))
    | reduce ((.seen // {}) | to_entries[] | select(.key as $k | [$up[].id] | index($k) | not)) as $g
        (.; if ($g.value | type) == "object" then charge($last; $now; $g.value.rate; $g.value.project) else charge($last; $now; $g.value; "none") end)
    | charge($last; $now; (.ce.other_h // 0.05); "other")
    | .seen = ($up | map({(.id): {rate, project}}) | add // {})
    | .tick = $now
    | ($now - 40 * 86400 | strftime("%Y-%m-%d")) as $old
    | .days = (.days // {} | with_entries(select(.key >= $old)))
    | .tags = (.tags // {} | with_entries(select(.key >= $old)))' "$1" > "$1.new" && mv "$1.new" "$1"
}

# So far: "<Glyd this month> <CI this month> <CI today>". Glyd: each day the higher of Cost Explorer (less Starlings) and the ledger; CI: the ledger's glyd-ci.
spend() { # ledger file
  jq -r --argjson now "$NOW" '
    ($now | strftime("%Y-%m")) as $m | ($now | strftime("%Y-%m-%d")) as $d
    | (.days // {}) as $l | (.ce.days // {}) as $c | (.tags // {}) as $t
    | [([$l + $c | keys[] | select(startswith($m)) | [$l[.] // 0, $c[.] // 0] | max] | add // 0),
       ([$t | to_entries[] | select(.key | startswith($m)) | .value["glyd-ci"] // 0] | add // 0),
       ($t[$d]["glyd-ci"] // 0)]
    | map(. * 100 | round / 100) | "\(.[0]) \(.[1]) \(.[2])"' "$1"
}
# Exit 0 when the spend ($1: spend's line) is within $2 dollars (a margin, or an hour of a machine) of no cap
within() {
  local a ci cid
  read -r a ci cid <<< "$1"
  jq -ne --argjson a "$a" --argjson ci "$ci" --argjson d "$cid" --argjson x "$2" --argjson ca "$CAP_MONTH" --argjson cc "$CAP_CI" --argjson cd "$CAP_DAY" \
    '$a + $x <= $ca and $ci + $x <= $cc and $d + $x <= $cd' > /dev/null
}
caps_text() { local a ci cid; read -r a ci cid <<< "$1"; echo "\$$a this month of \$$CAP_MONTH (Glyd), CI \$$ci of \$$CAP_CI, CI today \$$cid of \$$CAP_DAY"; }

# Jobs queued for a pool, in the runs in progress of the workflows that have pool jobs and of this repository's own code (never a fork's pull request:
# a second guard beside the workflows' own): run id, pool label, seconds queued
WATCH=${AWS_WATCH:-".github/workflows/ci.yml"}
own_runs() { # runs JSON on stdin -> "<id> <updated_at>" of the watched workflows' runs of this repository's own code
  jq -r --arg w " $WATCH " --arg repo "$REPO" '.workflow_runs[]
    | select(. as $r | $w | contains(" " + $r.path + " "))
    | select(.head_repository.full_name == $repo and (.event != "pull_request" or .head_repository.fork == false))
    | "\(.id) \(.updated_at)"'
}
queued_jobs() {
  local s run
  # (GitHub answers 502 now and then: three tries, and a pass that still cannot list the runs starts and cancels nothing)
  for s in queued in_progress; do
    gh api "repos/$REPO/actions/runs?status=$s&per_page=100" > "$work/runs-$s.json" 2> /dev/null \
      || { sleep 5; gh api "repos/$REPO/actions/runs?status=$s&per_page=100" > "$work/runs-$s.json" 2> /dev/null; } \
      || { sleep 15; gh api "repos/$REPO/actions/runs?status=$s&per_page=100" > "$work/runs-$s.json"; } || return 1
  done
  cat "$work/runs-queued.json" "$work/runs-in_progress.json" | own_runs | sort -u > "$work/runs-at"
  cut -d' ' -f1 "$work/runs-at" > "$work/runs"
  # A run's jobs are asked for again only when the run has changed since the last pass of this process (GitHub's API allows the workflow's token
  # 1,000 requests an hour): "<run id> <label> <queued since>", kept per run and its updated_at; eight runs at a time.
  mkdir -p "$work/jobs"
  echo '.jobs[] | select(.status == "queued") | .run_id as $r | (.created_at | fromdateiso8601) as $c
    | .labels[] | select(startswith("aws-") or . == "ci-cpu") | "\($r) \(.) \($c)"' > "$work/queued.jq"
  while read -r run at; do [ -e "$work/jobs/$run-$at" ] || echo "$run $at"; done < "$work/runs-at" \
    | xargs -P 8 -n 2 sh -c 'f="$3/jobs/$4-$5"; gh api "repos/$1/actions/runs/$4/jobs?filter=latest&per_page=100" | jq -r -f "$2" > "$f.tmp" && mv "$f.tmp" "$f" || rm -f "$f.tmp"' _ "$REPO" "$work/queued.jq" "$work"
  while read -r run at; do cat "$work/jobs/$run-$at" 2> /dev/null; done < "$work/runs-at" | awk -v now="$NOW" '{ print $1, $2, now - $3 }' > "$work/queued"
  wc -l < "$work/runs" | tr -d ' ' > "$work/active"
}

# One runner, registered just in time for one job: its name and one-use configuration (and its id, to remove it if no machine starts)
jit_config() { # pool name -> JSON
  local wf=_work
  [ "$(pool_os "$1")" = windows ] && wf=w
  # (a just-in-time runner has only the labels given here: `self-hosted` too, as the workflows ask for it; the aws-ci-cpu pool's is the PC's `ci-cpu`)
  local label=$1
  [ "$1" = aws-ci-cpu ] && label=ci-cpu
  gha api -X POST "repos/$REPO/actions/runners/generate-jitconfig" -f name="$2" -F runner_group_id=1 -f "labels[]=self-hosted" -f "labels[]=$label" -f work_folder="$wf"
}

launch() { # pool -> instance id on stdout; 1 when no subnet would take it; 2 when the account's vCPU quota is full (not a failure: wait)
  local pool=$1 type ami os ud src name rid market subnet id disk quota=0
  type=$(pool_type "$pool"); ami=$(pool_ami "$pool"); os=$(pool_os "$pool")
  if [ -z "$ami" ] || [ -z "$SUBNETS" ] || [ -z "$SG" ]; then say "$pool: no image, subnets or security group configured"; return 1; fi
  if [ "$DRY" = 1 ]; then say "(dry run) would start $type for $pool"; echo dry-run; return 0; fi
  name="$pool-$(openssl rand -hex 4)"
  jit_config "$pool" "$name" > "$work/jit.json"
  rid=$(jq -r .runner.id "$work/jit.json")
  ud="$work/ud-$pool"
  if [ "$os" = windows ]; then src="$here/runner-windows.ps1"; disk=100; else src="$here/runner-linux.sh"; disk=80; fi
  ( umask 077; jq -r .encoded_jit_config "$work/jit.json" > "$work/jit.txt" )
  awk -v jitfile="$work/jit.txt" 'BEGIN { getline jit < jitfile } { gsub(/__JIT__/, jit); print }' "$src" \
    | sed -e "s|__NAME__|$name|g" -e "s|__IDLE_MIN__|$IDLE_MIN|g" -e "s|__HARD_MIN__|$HARD_MIN|g" > "$ud"
  rm -f "$work/jit.json" "$work/jit.txt"
  for market in $MARKETS; do
    local opts=()
    quota=0
    if [ "$market" = spot ]; then
      if [ "$(aws ec2 describe-instances --filters Name=tag:Project,Values=glyd-ci Name=tag-key,Values=Pool Name=tag:Market,Values=spot Name=instance-state-name,Values=pending,running \
          --query 'length(Reservations[].Instances[])' --output text)" -ge "$SPOT_MAX" ]; then say "$pool: CI holds $SPOT_MAX spot machines: on-demand"; continue; fi
      opts=(--instance-market-options 'MarketType=spot,SpotOptions={SpotInstanceType=one-time,InstanceInterruptionBehavior=terminate}')
    fi
    for subnet in $SUBNETS; do
      if id=$(aws ec2 run-instances --image-id "$ami" --instance-type "$type" --subnet-id "$subnet" --security-group-ids "$SG" \
          ${opts[@]+"${opts[@]}"} --instance-initiated-shutdown-behavior terminate \
          --block-device-mappings "DeviceName=/dev/sda1,Ebs={VolumeSize=$disk,VolumeType=gp3,DeleteOnTermination=true}" \
          --metadata-options 'HttpTokens=required,HttpPutResponseHopLimit=1,HttpEndpoint=enabled' \
          --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=glyd-ci},{Key=Pool,Value=$pool},{Key=Runner,Value=$name},{Key=Name,Value=glyd-ci-$pool},{Key=Market,Value=$market}]" \
              'ResourceType=volume,Tags=[{Key=Project,Value=glyd-ci}]' \
          --user-data "file://$ud" --query 'Instances[0].InstanceId' --output text 2> "$work/run.err"); then
        say "$pool: started $id ($type, $market, $subnet) for runner $name"
        echo "$name" >> "$work/launched"
        # (a by-hand run with AWS_LEDGER_TSV set also adds the machine to that file: id, type, tag, start, stop, price, cost; tab-separated)
        if [ -n "${AWS_LEDGER_TSV:-}" ]; then
          printf '%s\t%s\t%s\t%s\t\t%s\t\n' "$id" "$type" "glyd-ci/$pool" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(price "$type" "$os")" >> "$AWS_LEDGER_TSV"
        fi
        rm -f "$ud"; echo "$id"; return 0
      fi
      say "$pool: $market in $subnet: $(grep -o 'An error occurred.*' "$work/run.err" | cut -c1-160)"
      # (the account's spot or on-demand vCPU quota is full: no other subnet has room either)
      if grep -qE 'MaxSpotInstanceCountExceeded|VcpuLimitExceeded' "$work/run.err"; then quota=1; break; fi
    done
  done
  rm -f "$ud"
  gha api -X DELETE "repos/$REPO/actions/runners/$rid" > /dev/null || true
  [ "$quota" = 0 ] || return 2
  return 1
}

tick() {
  local L="$work/ledger.json" I="$work/inst.json" sp a ci cid state why
  if [ ! -s "$L" ]; then
    gha variable get "$LEDGER_VAR" -R "$REPO" > "$L" 2> /dev/null || echo '{}' > "$L"
    jq -e 'type == "object"' "$L" > /dev/null 2>&1 || echo '{}' > "$L"
    CUR=$(gha variable get AWS_CI -R "$REPO" 2> /dev/null || echo "")
    WROTE=$NOW
  fi

  if ! instances > "$I" 2> "$work/aws.err"; then
    say "AWS: $(tail -1 "$work/aws.err")"
    jq --argjson now "$NOW" '.state = "fallback" | .why = "AWS refused the scaler" | .since = $now' "$L" > "$L.new" && mv "$L.new" "$L"
    [ "$CUR" = fallback ] || { setvar AWS_CI fallback; CUR=fallback; }
    setvar "$LEDGER_VAR" "$(jq -c . "$L")"
    return 1
  fi
  cost_explorer "$L"
  ledger_update "$L" "$I"
  sp=$(spend "$L")

  # the state the workflows read (the margins: $20 of the account's month, $15 of CI's, $3 of CI's day)
  state=on; why=""
  read -r a ci cid <<< "$sp"
  if ! jq -ne --argjson a "$a" --argjson ci "$ci" --argjson d "$cid" --argjson ca "$CAP_MONTH" --argjson cc "$CAP_CI" --argjson cd "$CAP_DAY" \
      '$a < $ca - 20 and $ci < $cc - 15 and $d < $cd - 3' > /dev/null; then
    state=capped; why="spend: $(caps_text "$sp")"
  elif [ "$(jq -r '.state // ""' "$L")" = fallback ] && [ $((NOW - $(jq -r '.since // 0' "$L"))) -lt 1800 ]; then
    state=fallback; why=$(jq -r '.why // ""' "$L")
  fi

  # demand and supply
  if ! queued_jobs; then say "GitHub did not list the runs: nothing started or cancelled this pass"; : > "$work/queued"; echo 1 > "$work/active"; fi
  # (without the list of runners nothing is started or ended this pass: an empty list would read as every machine done)
  if ! gha api "repos/$REPO/actions/runners?per_page=100" --jq '.runners[] | select(.name | startswith("aws-")) | "\(.name) \(.status) \(.busy)"' > "$work/runners"; then
    say "GitHub did not list the runners: nothing started or ended this pass"; return 1
  fi
  cut -d' ' -f1 "$work/runners" | sed 's/$/ /' > "$work/runner-ids-all"
  local pool type rate q idle booting alive total need n name rc fails=""
  total=$(jq '[.[] | select(.pool != null and (.state == "pending" or .state == "running"))] | length' "$I")
  for pool in $POOLS; do
    q=$(awk -v p="$pool" -v o="$OVERFLOW_AFTER" '$2 == p || (p == "aws-ci-cpu" && $2 == "ci-cpu" && $3 >= o)' "$work/queued" | wc -l | tr -d ' ')
    idle=$(awk -v p="$pool-" 'index($1, p) == 1 && $2 == "online" && $3 == "false"' "$work/runners" | wc -l | tr -d ' ')
    alive=$(jq --arg p "$pool" '[.[] | select(.pool == $p and (.state == "pending" or .state == "running"))] | length' "$I")
    # (started in the last 15 minutes and its runner registered but not online yet: a runner that is gone has had its job)
    booting=0
    for name in $(jq -r --arg p "$pool" --argjson now "$NOW" '.[] | select(.pool == $p and (.state == "pending" or .state == "running") and ($now - .launch) < 900) | .runner // "none"' "$I"); do
      if ! grep -q "^$name online" "$work/runners" && grep -q "^$name " "$work/runner-ids-all" 2> /dev/null; then booting=$((booting + 1)); fi
    done
    need=$((q - idle - booting))
    type=$(pool_type "$pool"); rate=$(price "$type" "$(pool_os "$pool")")
    say "$pool: $q queued, $idle idle, $booting starting, $alive up ($type, \$$rate/h)"
    [ "$need" -gt 0 ] || continue
    if ! within "$sp" "$rate"; then
      say "$pool: cap: another hour would pass it ($(caps_text "$sp")); nothing started"
      fails="$fails $pool"; continue
    fi
    n=$need
    [ $((MAX_POOL - alive)) -lt "$n" ] && n=$((MAX_POOL - alive))
    [ $((MAX_CPU - total)) -lt "$n" ] && n=$((MAX_CPU - total))
    while [ "$n" -gt 0 ]; do
      rc=0
      launch "$pool" > /dev/null || rc=$?
      if [ "$rc" = 0 ]; then
        total=$((total + 1))
        jq --arg p "$pool" 'del(.fail[$p])' "$L" > "$L.new" && mv "$L.new" "$L"
      elif [ "$rc" = 2 ]; then
        # (the account's vCPU quota is full, Starlings or the build machine holding part of it: the job waits for a machine to end; no fallback)
        say "$pool: the account's vCPU quota is full: its jobs wait for a machine to end"; break
      else
        jq --arg p "$pool" --argjson now "$NOW" '.fail[$p] = (.fail[$p] // $now)' "$L" > "$L.new" && mv "$L.new" "$L"
        fails="$fails $pool"; break
      fi
      n=$((n - 1))
    done
  done

  # no machine for 10 minutes (capacity, quota): GitHub's runners for 30 minutes
  if [ "$state" = on ] && jq -e --argjson now "$NOW" '[.fail // {} | .[] | select($now - . >= 600)] | length > 0' "$L" > /dev/null; then
    state=fallback; why="no machine could be started for 10 minutes:$(jq -r '.fail | keys | join(" ")' "$L")"
    jq --argjson now "$NOW" --arg why "$why" '.since = $now | .why = $why | .fail = {}' "$L" > "$L.new" && mv "$L.new" "$L"
  fi
  # jobs that wait for a pool that will not get a machine: their runs are cancelled, and their failed jobs run again (on GitHub's runners) next pass
  if [ "$state" != on ]; then
    for pool in $fails; do
      awk -v p="$pool" '$2 == p && $3 >= 600 {print $1}' "$work/queued"
    done | sort -u > "$work/stuck"
    while read -r run; do
      if [ "$DRY" = 1 ]; then say "(dry run) would cancel run $run and run its failed jobs again"; continue; fi
      say "run $run: cancelled, to run again on GitHub's runners"
      gh api -X POST "repos/$REPO/actions/runs/$run/cancel" > /dev/null || true
      jq --argjson r "$run" --argjson now "$NOW" '.rerun = ((.rerun // []) + [$r] | unique) | .cancelled[($r | tostring)] = $now' "$L" > "$L.new" && mv "$L.new" "$L"
    done < "$work/stuck"
  fi
  # (a job queued for a label no runner has does not always take a plain cancel: force-cancel it after 2 minutes)
  for run in $(jq -r '.rerun // [] | .[]' "$L"); do
    if [ "$(gh api "repos/$REPO/actions/runs/$run" --jq .status 2> /dev/null)" = completed ]; then
      [ "$DRY" = 1 ] || gh api -X POST "repos/$REPO/actions/runs/$run/rerun-failed-jobs" > /dev/null || true
      jq --argjson r "$run" '.rerun -= [$r] | del(.cancelled[($r | tostring)])' "$L" > "$L.new" && mv "$L.new" "$L"
    elif [ $((NOW - $(jq -r --arg r "$run" '.cancelled[$r] // 0' "$L"))) -ge 120 ] && [ "$DRY" != 1 ]; then
      gh api -X POST "repos/$REPO/actions/runs/$run/force-cancel" > /dev/null || true
    fi
  done

  # tidying: a pool's runner whose machine is gone is removed; a pool's machine ends when its runner is gone (its one job is done) 2 minutes after it
  # started, when its runner is still not online after 20 minutes, or past its hard stop. (The machines as they are now, those this process started
  # among them: a runner still booting is offline, and must not be taken for one whose machine is gone.) A runner is removed only when two passes
  # in a row found it with no machine: one registered by another process (a start by hand, start.sh) between this pass's two listings has its
  # machine by the next pass; removed at once, its machine started and found no registration.
  instances > "$I" || return 1
  gha api "repos/$REPO/actions/runners?per_page=100" --jq '.runners[] | select(.name | startswith("aws-")) | "\(.id) \(.name) \(.status)"' > "$work/runner-ids" || return 1
  : > "$work/orphans.now"
  while read -r rid name status; do
    if [ "$status" = offline ] && ! grep -qx "$name" "$work/launched" 2> /dev/null \
        && ! jq -e --arg n "$name" '.[] | select(.runner == $n and (.state == "pending" or .state == "running"))' "$I" > /dev/null; then
      echo "$name" >> "$work/orphans.now"
      grep -qx "$name" "$work/orphans" 2> /dev/null || continue
      if [ "$DRY" = 1 ]; then say "(dry run) would remove runner $name"; else gha api -X DELETE "repos/$REPO/actions/runners/$rid" > /dev/null && say "removed runner $name"; fi
    fi
  done < "$work/runner-ids"
  mv "$work/orphans.now" "$work/orphans"
  jq -r --argjson now "$NOW" --argjson hard "$HARD_MIN" '.[] | select(.pool != null and (.state == "pending" or .state == "running") and (($now - .launch) > 120))
      | "\(.id) \(.runner // "none") \($now - .launch) \($now - .launch > $hard * 60 + 900)"' "$I" > "$work/old"
  local end
  while read -r iid name age late; do
    end=""
    if [ "$late" = true ]; then end="past its hard stop"
    elif ! grep -q "^$name " "$work/runner-ids-all"; then end="its runner is gone: its job is done"
    elif [ "$age" -gt 1200 ] && ! grep -q "^$name online" "$work/runners"; then end="its runner not online after 20 minutes"; fi
    [ -n "$end" ] || continue
    if [ "$DRY" = 1 ]; then say "(dry run) would end $iid ($end)"; else aws ec2 terminate-instances --instance-ids "$iid" > /dev/null && say "ended $iid ($end)"; fi
  done < "$work/old"

  # (fields others read, kept stable: state, why, month and day (Glyd's, Starlings not in them), ci_month, ci_day, days, tags, ce, tick)
  jq --arg s "$state" --arg why "$why" --argjson a "$a" --argjson ci "$ci" --argjson d "$cid" --argjson now "$NOW" '
    ($now | strftime("%Y-%m-%d")) as $t
    | .state = $s | .why = $why | .month = $a | .ci_month = $ci | .ci_day = $d
    | .day = ([(.days[$t] // 0), (.ce.days[$t] // 0)] | max | . * 100 | round / 100)
    | if $s != "fallback" then del(.since) else . end' "$L" > "$L.new" && mv "$L.new" "$L"
  # (the ledger's state is the one truth; AWS_CI follows it: at once when the state changes, and again with every write of the ledger, so a
  # hand-set AWS_CI lasts at most 5 minutes; to keep the pools off, unset their variables or AWS_SCALER)
  if [ "$CUR" != "$state" ]; then
    setvar AWS_CI "$state"; say "AWS_CI: ${CUR:-unset} -> $state${why:+ ($why)}"; CUR=$state; WROTE=0
  fi
  if [ "${FINAL:-1}" = 1 ] || [ $((NOW - WROTE)) -ge 300 ]; then
    setvar "$LEDGER_VAR" "$(jq -c . "$L")"; WROTE=$NOW
    [ "$LEDGER_VAR" != AWS_CI_LEDGER ] || setvar AWS_CI "$state"
  fi
  say "spend: $(caps_text "$sp"); AWS_CI=$state; $(cat "$work/active") runs active"
}

case "${1:-tick}" in
  tick) tick ;;
  loop)
    end=$((NOW + ${2:-540}))
    while :; do
      FINAL=0 tick || true
      [ "${AWS_LOOP_IDLE:-0}" = 1 ] || [ "$(cat "$work/active" 2> /dev/null || echo 0)" -gt 0 ] || break
      [ $(($(date +%s) + 60)) -lt "$end" ] || break
      sleep 60
      NOW=$(date +%s)
    done
    if [ -s "$work/ledger.json" ]; then
      setvar "$LEDGER_VAR" "$(jq -c . "$work/ledger.json")"
      [ "$LEDGER_VAR" != AWS_CI_LEDGER ] || setvar AWS_CI "$(jq -r '.state // "on"' "$work/ledger.json")"
    fi ;;
  launch)
    pool=${2:?pool}
    case " $POOLS " in *" $pool "*) ;; *) say "pool is one of: $POOLS"; exit 2 ;; esac
    L="$work/ledger.json"
    gha variable get "$LEDGER_VAR" -R "$REPO" > "$L" 2> /dev/null || echo '{}' > "$L"
    rate=$(price "$(pool_type "$pool")" "$(pool_os "$pool")")
    sp=$(spend "$L")
    if ! within "$sp" "$rate"; then say "refused: another hour of $pool (\$$rate) would pass a cap ($(caps_text "$sp"))"; exit 3; fi
    launch "$pool" ;;
  selftest)
    # (no AWS, no GitHub: the fork filter and the cap, on made-up runs and ledgers; ci.yml's workflow-lint job runs it)
    REPO=owner/repo
    got=$(jq -n '{workflow_runs: [
      {id: 1, path: ".github/workflows/ci.yml", event: "pull_request", head_repository: {full_name: "owner/repo", fork: false}},
      {id: 2, path: ".github/workflows/ci.yml", event: "pull_request", head_repository: {full_name: "someone/repo", fork: true}},
      {id: 3, path: ".github/workflows/ci.yml", event: "push", head_repository: {full_name: "owner/repo", fork: false}},
      {id: 4, path: ".github/workflows/tree.yml", event: "pull_request", head_repository: {full_name: "owner/repo", fork: true}},
      {id: 5, path: ".github/workflows/gpu.yml", event: "push", head_repository: {full_name: "owner/repo", fork: false}}]}' | own_runs | cut -d' ' -f1 | tr '\n' ' ')
    [ "$got" = "1 3 " ] || { say "selftest: the run filter kept '$got', not '1 3 '"; exit 1; }
    d=$(jq -nr --argjson t "$NOW" '$t | strftime("%Y-%m-%d")')
    # (CI $0.20 under its day's cap: refused; the account's month at $580 with CI well under its caps: refused too)
    echo "{\"days\":{\"$d\":30},\"tags\":{\"$d\":{\"glyd-ci\":$((CAP_DAY - 1)).8,\"glyd-dev\":5}},\"ce\":{\"days\":{\"$d\":3}}}" > "$work/l.json"
    sp=$(spend "$work/l.json")
    [ "$sp" = "30 $((CAP_DAY - 1)).8 $((CAP_DAY - 1)).8" ] || { say "selftest: spend '$sp'"; exit 1; }
    if within "$sp" "$(price c7i.2xlarge linux)"; then say "selftest: CI \$0.20 under its day's cap did not refuse a launch"; exit 1; fi
    echo "{\"days\":{\"$d\":10},\"tags\":{\"$d\":{\"glyd-ci\":1}},\"ce\":{\"days\":{\"$d\":$((CAP_MONTH - 20))}}}" > "$work/l.json"
    if within "$(spend "$work/l.json")" 25; then say "selftest: the account \$20 under its month's cap did not refuse"; exit 1; fi
    # (Starlings, a budget of its own, is not in Glyd's cap however much it spends)
    jq -n --arg d "$d" '{days: {($d): 10}, tags: {($d): {"glyd-ci": 2, starlings: 900}}, ce: {days: {($d): 10}, account: {($d): 910}}}' > "$work/l.json"
    within "$(spend "$work/l.json")" 1 || { say "selftest: Starlings' spend counted in Glyd's cap"; exit 1; }
    say "selftest: a fork's pull request is not served; a launch is refused \$0.20 under CI's day cap and near Glyd's month cap; Starlings is not counted" ;;
  status)
    L="$work/ledger.json"
    gha variable get "$LEDGER_VAR" -R "$REPO" > "$L" 2> /dev/null || echo '{}' > "$L"
    echo "AWS_CI=$(gha variable get AWS_CI -R "$REPO" 2> /dev/null || echo unset)  spend: $(caps_text "$(spend "$L")")"
    jq -r '"ledger: last pass \(.tick // 0 | todate), state \(.state // "-") \(.why // "")"' "$L"
    aws ec2 describe-instances --filters Name=tag:Project,Values=glyd-ci Name=instance-state-name,Values=pending,running,stopping,shutting-down \
      --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime,Tags[?Key==`Pool`]|[0].Value,Tags[?Key==`Market`]|[0].Value]' --output text
    gha api "repos/$REPO/actions/runners?per_page=100" --jq '.runners[] | select(.name | startswith("aws-")) | "\(.name) \(.status) busy=\(.busy)"' ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
