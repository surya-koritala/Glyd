#!/usr/bin/env bash
# CI runner pools on AWS (us-east-1): a machine is started for each job queued for a pool; it runs that one job and ends, or ends after 10 minutes with no job,
# or 6 hours after it starts. Run by .github/workflows/runners.yml (its scaler job); by hand too (it then uses the AWS profile and gh login of the shell).
#
#   runners.sh tick             one pass: count the spend, set AWS_CI, start runners for queued jobs, move a sleeping Mac's job, run again a job whose
#                               spot machine AWS took back, run again the failed jobs of a run whose every failure died with its runner, tidy up
#   runners.sh loop [SECONDS]   a pass a minute while a run is in progress, for at most SECONDS (default 540); one pass when nothing runs (AWS_LOOP_IDLE=1:
#                               a pass a minute for SECONDS whatever runs)
#   runners.sh launch POOL      start one runner of POOL now (the spend cap still applies)
#   runners.sh status           the pools, their runners and machines, and the spend
#   runners.sh selftest         the fork filter, the cap, the ledger's reads and writes, the count of queued jobs, the Mac's move, the job run again
#                               after AWS took back its spot machine and the run whose jobs died with their runners, on made-up data (no AWS, no GitHub)
#   DRY_RUN=1 ...               decide and print, change nothing (no machine started or ended, no variable written, no run cancelled or run again)
#
# Pools (the label a job asks for: runs-on ["self-hosted","<label>"]):
#   aws-linux-x64    c7i.2xlarge  image.sh's CI image   runner-linux.sh  the seconds-long Linux jobs (the PC's light runners carry the label too)
#   aws-ci-cpu       c7i.2xlarge  image.sh's CI image   runner-linux.sh  the PC's heavy jobs, label `ci-cpu` (below)
#   aws-linux-arm64  c7g.2xlarge  image.sh's CI image   runner-linux.sh  the aarch64 platform jobs
#   aws-windows-x64  c7i.2xlarge  windows-image.ps1's   runner-windows.ps1
# (runner-linux.sh works on Canonical's plain Ubuntu 24.04 too: it installs at boot what the image has.)
# The aws-ci-cpu runners carry `ci-cpu` (and only it), the label the PC's CPU runners carry too: a job sent there (ci.yml's builds while AWS_CI is on: the build and test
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
# account and of the Project tags (a cost-allocation tag since 2026-12-07, December's earlier days filled in), which it has in full a day or so later:
# a day, of the whole account and of CI, counts at the higher of the two. The ledger is read at a scaler run's start and again before each write, and
# each write keeps the higher of each day's counts (the variable's and the run's): a pass that cannot read it writes nothing, so its history is never
# lost. The ledger's `state` is the one truth; AWS_CI, which the workflows read, follows it (at once on a change, and again with every write of the
# ledger, every 5 minutes):
#   on        the pools (ci.yml sends jobs to their labels while AWS_CI is on, and the PC's builds to ci-cpu where CI_RUNNER names the PC)
#   capped    within $20 of AWS_CAP_MONTH (600, Glyd), $15 of AWS_CAP_CI_MONTH (350, CI) or $3 of AWS_CAP_DAY (25, CI today): new jobs go to
#             GitHub's runners (the PC's to the PC); jobs already queued for a pool still get a machine until one more hour of it would pass a cap
#   fallback  no machine could be started (capacity, quota, an AWS error) for 10 minutes: GitHub's runners for 30 minutes, then the pools again
# A job left queued for a pool that gets no machine (a cap reached, no capacity) is cancelled with its run and the run's failed jobs run again, on
# GitHub's runners: CI does not stop for the cap.
#
# The owner's Mac (ci.yml sends the macOS jobs there, label glyd-mac, when it is online as the gate passes) may go to sleep after that: a run whose glyd-mac
# job has waited MAC_WAIT seconds (600) with no runner, and nothing else of the run queued or running but that job's dependents (`Full tier`,
# `CI result`), is added to the repository variable MACOS_FALLBACK (run ids, space-separated, the last 20), cancelled, and its failed jobs are run again
# once it has ended: the macOS job of a run listed there goes to GitHub's macOS (ci.yml reads the variable again for the re-run). A run is moved once.
#
# A spot machine that AWS takes back mid-job (its spot request's status `instance-terminated-no-capacity`; the machine ends with the reason
# Server.SpotInstanceTermination) ends its job as "the self-hosted runner lost communication with the server": the job that ran on it is recorded in the
# ledger (`reclaimed`, the last 20) and, once its run has ended with that job failed, run again (GitHub's re-run of a job: the job and the jobs that
# need it, `CI result` among them); while the job run again waits for a machine, its pool's machines are started on-demand. A run's job is run again so
# once (by its name): lost a second time, it stays failed.
#
# A job that died with its runner (any machine that shut down or went under it mid-job: .github/scripts/runner-lost.sh) fails though its work did not: a
# run of ci.yml that ended failed in the last hour, at its first attempt, every failed job of it (the result jobs apart) dead so, has its failed jobs run
# again once (the ledger's `lost`, the last 30 runs looked at). The rolling issue "Main: slow checks failing" is not opened for such a run
# (.github/scripts/main-checks.sh).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../runner-lost.sh
. "$here/../runner-lost.sh"
REPO=${GITHUB_REPOSITORY:-surya-koritala/Glyd}
export AWS_DEFAULT_REGION=${AWS_REGION:-us-east-1}
CAP_MONTH=${AWS_CAP_MONTH:-600}
CAP_CI=${AWS_CAP_CI_MONTH:-350}
CAP_DAY=${AWS_CAP_DAY:-25}
MAX_CPU=${AWS_MAX_MACHINES:-12}
MAX_POOL=${AWS_MAX_POOL:-8}
IDLE_MIN=${IDLE_MIN:-10}
OVERFLOW_AFTER=${AWS_OVERFLOW_AFTER:-120}
MARKETS=${AWS_MARKETS:-spot on-demand}  # ("on-demand" alone: no spot machine, which AWS may take back mid-job; a job lost so runs again on-demand: reclaim)
# (the account's spot quota for these types is 32 vCPU, shared with the project's other machines: CI holds at most AWS_SPOT_MAX spot machines, 3 = 24 vCPU)
SPOT_MAX=${AWS_SPOT_MAX:-3}
LEDGER_VAR=${AWS_LEDGER_VAR:-AWS_CI_LEDGER}  # (another name for a test: a made-up ledger beside the real one)
HARD_MIN=${HARD_MIN:-360}
MAC_WAIT=${MAC_WAIT:-600}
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
# A repository variable, through the REST API (the PC's gh, 2.46, has no `gh variable get`: before this, every read failed there, unseen, and each scaler
# run began with an empty ledger and wrote it back): its value on stdout; 0 read, 4 not set (HTTP 404), 1 not read after three tries (the error said)
getvar() { # name
  local i
  for i in 1 2 3; do
    if gha api "repos/$REPO/actions/variables/$1" --jq .value 2> "$work/getvar.err"; then return 0; fi
    if grep -q 'HTTP 404' "$work/getvar.err"; then return 4; fi
    say "$1 not read (try $i of 3): $(tr '\n' ' ' < "$work/getvar.err" | cut -c1-200)"
    [ "$i" = 3 ] || sleep $((${GETVAR_PAUSE:-5} * i))
  done
  return 1
}

# The ledger as the variable holds it now, into the file $1; 1 when it cannot be read (not answered, not set, not a JSON object): the pass then writes
# nothing, as a ledger begun again from nothing would lose the month. A ledger that does not exist yet starts empty only with AWS_LEDGER_NEW=1 (by hand).
load_ledger() { # file
  local rc=0
  getvar "$LEDGER_VAR" > "$1.read" || rc=$?
  if [ "$rc" = 4 ] && [ "${AWS_LEDGER_NEW:-0}" = 1 ]; then echo '{}' > "$1.read"; rc=0; fi
  if [ "$rc" = 0 ] && ! jq -e 'type == "object"' "$1.read" > /dev/null 2>&1; then
    say "$LEDGER_VAR is not a JSON object (to begin it again, by hand: gh variable set $LEDGER_VAR --body '{}')"; rc=1
  fi
  if [ "$rc" != 0 ]; then
    rm -f "$1.read"
    [ "$rc" != 4 ] || say "$LEDGER_VAR is not set (AWS_LEDGER_NEW=1 begins it, by hand)"
    return 1
  fi
  mv "$1.read" "$1"
}
# Writes the ledger in file $1, merged with the variable as it is now: each day's count is the higher of the two (two writers that counted the same hours
# do not add up, and one that lost its history does not lower it); Cost Explorer's answer is the newer one; days past 40 are dropped. Not written (1) when
# the variable cannot be read.
write_ledger() { # file
  if ! load_ledger "$work/ledger.var"; then say "$LEDGER_VAR not written this pass"; return 1; fi
  jq --slurpfile v "$work/ledger.var" --argjson now "$NOW" '
    def hi($a; $b): if ($a | type) == "object" or ($b | type) == "object"
      then reduce ((($a // {}) | keys) + (($b // {}) | keys) | unique)[] as $k ({}; .[$k] = hi($a[$k]; $b[$k]))
      elif $a == null then $b elif $b == null then $a else [$a, $b] | max end;
    ($now - 40 * 86400 | strftime("%Y-%m-%d")) as $old
    | def recent: with_entries(select(.key >= $old));
    $v[0] as $o
    | .days = (hi(.days; $o.days) // {} | recent) | .tags = (hi(.tags; $o.tags) // {} | recent)
    | if (.starlings_days // $o.starlings_days) != null then .starlings_days = hi(.starlings_days; $o.starlings_days) else . end
    | if ($o.ce.at // 0) > (.ce.at // 0) then .ce = $o.ce else . end' "$1" > "$1.new" && mv "$1.new" "$1"
  setvar "$LEDGER_VAR" "$(jq -c . "$1")"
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
# fee), CI's share of each day (the tag Project=glyd-ci), and the hourly rate of what is neither EC2 compute nor a fixed fee (disks of stopped machines,
# snapshots, addresses), from the days before yesterday.
cost_explorer() { # ledger file -> ledger file
  local at start end
  at=$(jq -r '.ce.at // 0' "$1")
  # (a ledger from before CI's share was asked for: at once)
  if [ $((NOW - at)) -lt 21600 ] && jq -e '.ce.ci != null' "$1" > /dev/null; then return 0; fi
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
       ci: ([.Groups[] | select(.Keys[1] == "Project$glyd-ci") | .Metrics.UnblendedCost.Amount | tonumber] | add // 0),
       compute: ([.Groups[] | select(.Keys[0] == "Amazon Elastic Compute Cloud - Compute") | .Metrics.UnblendedCost.Amount | tonumber] | add // 0),
       fixed: ([.Groups[] | select(.Keys[0] | test("Support|Tax")) | .Metrics.UnblendedCost.Amount | tonumber] | add // 0)})) as $days
    | ($now - 2 * 86400 | strftime("%Y-%m-%d")) as $cut
    | ([$days[] | select(.d < $cut)]) as $full
    | .ce = {at: $now, account: ($days | map({(.d): .total}) | add // {}),
             days: ($days | map(. as $x | {(.d): ([$x.total - ([$x.starl, ($L.tags[$x.d].starlings // 0), ($L.starlings_days[$x.d] // 0)] | max), 0] | max)}) | add // {}),
             ci: ($days | map({(.d): .ci}) | add // {}),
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

# So far: "<Glyd this month> <CI this month> <CI today>". Glyd: each day the higher of Cost Explorer (less Starlings) and the ledger; CI: each day the
# higher of the ledger's glyd-ci and Cost Explorer's.
spend() { # ledger file
  jq -r --argjson now "$NOW" '
    ($now | strftime("%Y-%m")) as $m | ($now | strftime("%Y-%m-%d")) as $d
    | (.days // {}) as $l | (.ce.days // {}) as $c | (.tags // {}) as $t | (.ce.ci // {}) as $cc
    | def ci(k): [$t[k]["glyd-ci"] // 0, $cc[k] // 0] | max;
    [([$l + $c | keys[] | select(startswith($m)) | [$l[.] // 0, $c[.] // 0] | max] | add // 0),
       ([$t + $cc | keys[] | select(startswith($m)) | ci(.)] | add // 0),
       ci($d)]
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
# The runs, then each run's jobs: $work/alljobs has a line a job (tab-separated: run id, job id, status, queued since, its runner or `-` before one has
# taken it, labels joined by commas, name, the run's attempt, its conclusion or `-`), $work/queued a line a job queued for a pool with no runner yet
# ("<run> <label> <seconds queued>").
queued_jobs() {
  local s run at f i
  # (GitHub answers 502 now and then: three tries, and a pass that still cannot list the runs starts and cancels nothing)
  for s in queued in_progress; do
    for i in 1 2 3; do
      if gh api "repos/$REPO/actions/runs?status=$s&per_page=100" > "$work/runs-$s.json" 2> "$work/runs.err"; then break; fi
      say "the $s runs not listed (try $i of 3): $(tr '\n' ' ' < "$work/runs.err" | cut -c1-200)"
      [ "$i" != 3 ] || return 1
      sleep $((${GETVAR_PAUSE:-5} * i))
    done
  done
  # (a run in both lists, between the two requests: its newer line)
  cat "$work/runs-queued.json" "$work/runs-in_progress.json" | own_runs | sort -k1,1 -k2,2r | awk '!seen[$1]++' > "$work/runs-at"
  cut -d' ' -f1 "$work/runs-at" > "$work/runs"
  # A run's jobs are asked for again when the run has changed, while it has a job still queued, and at least every 3 minutes (a job a runner has taken
  # does not always change the run's updated_at: on 2026-12-09 two Windows jobs counted as queued for 15 minutes after their machines took them had
  # three more machines started), and not otherwise (the workflow's token may make 1,000 requests an hour); eight runs at a time. A run whose jobs
  # could not be read has none this pass.
  mkdir -p "$work/jobs"
  echo '.jobs[] | [.run_id, .id, .status, ((.created_at // "1970-01-01T00:00:00Z") | fromdateiso8601),
    (if (.runner_name // "") == "" then "-" else .runner_name end), (.labels | join(",")), .name, (.run_attempt // 1), (.conclusion // "-")] | @tsv' > "$work/jobs.jq"
  while read -r run at; do
    f="$work/jobs/$run"
    if [ -s "$f" ] && [ "$(sed -n '1s/^# \([^ ]*\) .*$/\1/p' "$f")" = "$at" ] && [ $((NOW - $(sed -n '1s/^# [^ ]* //p' "$f"))) -lt 180 ] \
        && ! awk -F'\t' 'NR > 1 && $3 != "completed" && $3 != "in_progress" { q = 1 } END { exit !q }' "$f"; then
      continue
    fi
    echo "$run $at"
  done < "$work/runs-at" > "$work/fetch"
  # (-r: GNU xargs runs its command once on no input at all, which asked GitHub for the jobs of run "" every quiet pass: "gh: Not Found (HTTP 404)")
  xargs -r -P 8 -n 2 sh -c 'f="$3/jobs/$6"
    if [ -n "$4" ]; then cp "$4/$6.json" "$f.json"; else gh api "repos/$1/actions/runs/$6/jobs?filter=latest&per_page=100" > "$f.json"; fi \
      && { echo "# $7 $5"; jq -r -f "$2" "$f.json"; } > "$f.tmp" && mv "$f.tmp" "$f" \
      || { rm -f "$f" "$f.tmp"; echo "aws-runners: the jobs of run $6 were not read" >&2; }' _ "$REPO" "$work/jobs.jq" "$work" "${JOBS_FROM:-}" "$NOW" < "$work/fetch"
  while read -r run at; do [ ! -s "$work/jobs/$run" ] || tail -n +2 "$work/jobs/$run"; done < "$work/runs-at" > "$work/alljobs"
  awk -F'\t' -v now="$NOW" '$3 == "queued" && $5 == "-" { n = split($6, l, ","); for (i = 1; i <= n; i++) if (l[i] ~ /^aws-/ || l[i] == "ci-cpu") print $1, l[i], now - $4 }' \
    "$work/alljobs" > "$work/queued"
  wc -l < "$work/runs" | tr -d ' ' > "$work/active"
}

# A pool's demand and supply this pass: "<queued> <idle> <starting> <up> <need>". Starting: a machine of the pool started in the last 15 minutes (as AWS
# lists it, or by this process in the last 5, which AWS may not list yet) whose runner is registered and not online yet (a Windows machine takes 2.5-4
# minutes to be); a runner that is online and busy has taken a job, which is no longer queued.
pool_need() { # pool
  local pool=$1 q idle booting=0 alive name
  q=$(awk -v p="$pool" -v o="$OVERFLOW_AFTER" '$2 == p || (p == "aws-ci-cpu" && $2 == "ci-cpu" && $3 >= o)' "$work/queued" | wc -l | tr -d ' ')
  idle=$(awk -v p="$pool-" 'index($1, p) == 1 && $2 == "online" && $3 == "false"' "$work/runners" | wc -l | tr -d ' ')
  alive=$(jq --arg p "$pool" '[.[] | select(.pool == $p and (.state == "pending" or .state == "running"))] | length' "$work/inst.json")
  for name in $({ jq -r --arg p "$pool" --argjson now "$NOW" '.[] | select(.pool == $p and (.state == "pending" or .state == "running") and ($now - .launch) < 900) | .runner // "none"' "$work/inst.json"
      awk -v p="$pool" -v now="$NOW" '$2 == p && now - $3 < 300 { print $1 }' "$work/launched" 2> /dev/null || true; } | sort -u); do
    if ! grep -q "^$name online" "$work/runners" && grep -q "^$name " "$work/runner-ids-all" 2> /dev/null; then booting=$((booting + 1)); fi
  done
  echo "$q $idle $booting $alive $((q - idle - booting))"
}

# Runs whose glyd-mac job has waited MAC_WAIT seconds with no runner while nothing else of the run is queued or running (but its dependents)
mac_stuck() { # alljobs file -> run ids
  awk -F'\t' -v now="$NOW" -v wait="$MAC_WAIT" '
    { mac = ($3 == "queued" && $5 == "-" && ("," $6 ",") ~ /,glyd-mac,/) }
    mac && now - $4 >= wait { stuck[$1] = 1 }
    !mac && $3 != "completed" && $7 != "Full tier" && $7 != "CI result" { busy[$1] = 1 }
    END { for (r in stuck) if (!(r in busy)) print r }' "$1" | sort -n
}
# Each such run: added to MACOS_FALLBACK (the last 20), cancelled, and its failed jobs run again when it has ended (the .rerun list, below); the
# variable first: a run is cancelled only once its re-run is sure to go to GitHub's macOS. A run already listed is left as it is (moved once).
mac_fallback() { # ledger file
  local run list rc=0
  mac_stuck "$work/alljobs" > "$work/mac-stuck"
  [ -s "$work/mac-stuck" ] || return 0
  list=$(getvar MACOS_FALLBACK) || rc=$?
  if [ "$rc" = 1 ]; then say "MACOS_FALLBACK not read: no run moved off the Mac this pass"; return 0; fi
  while read -r run; do
    if [[ " $list " == *" $run "* ]]; then say "run $run: its macOS job waits for the Mac again after a move: left as it is"; continue; fi
    list=$(echo $list "$run" | tr ' ' '\n' | grep . | tail -n 20 | paste -sd ' ' -)
    if [ "$DRY" = 1 ]; then say "(dry run) would add run $run to MACOS_FALLBACK, cancel it and run its failed jobs again (its macOS job waited $((MAC_WAIT / 60)) minutes for the Mac)"; continue; fi
    if ! setvar MACOS_FALLBACK "$list"; then say "MACOS_FALLBACK not written: run $run left waiting for the Mac"; return 0; fi
    say "run $run: its macOS job waited $((MAC_WAIT / 60)) minutes for the Mac: cancelled, to run again on GitHub's macOS"
    gh api -X POST "repos/$REPO/actions/runs/$run/cancel" > /dev/null || true
    jq --argjson r "$run" --argjson now "$NOW" '.rerun = ((.rerun // []) + [$r] | unique) | .cancelled[($r | tostring)] = $now' "$1" > "$1.new" && mv "$1.new" "$1"
  done < "$work/mac-stuck"
}

# The pools' spot machines that AWS took back (it lists an ended machine for about an hour): "<runner> <pool> <instance>"
taken_back() {
  aws ec2 describe-instances --filters Name=tag:Project,Values=glyd-ci Name=tag-key,Values=Pool Name=instance-lifecycle,Values=spot \
      Name=instance-state-name,Values=shutting-down,terminated --output json \
    | jq -r '.Reservations[].Instances[] | select((.StateReason.Code // "") == "Server.SpotInstanceTermination")
        | (reduce (.Tags // [])[] as $x ({}; .[$x.Key] = $x.Value)) as $t
        | select(($t.Runner // "") != "" and ($t.Pool // "") != "") | "\($t.Runner) \($t.Pool) \(.InstanceId)"'
}
# A job whose spot machine AWS took back mid-job: recorded in the ledger (.reclaimed, the last 20) when its machine is found ended so; once its run has
# ended with the job failed, the job is run again (and the jobs that need it); while the job run again waits for a machine of its pool (an hour at most),
# the pool's machines start on-demand ($work/ondemand, read by `markets`). A run's job (by its name) is run again so once.
reclaim() { # ledger file
  local L=$1 runner pool iid run job attempt name i n at st ra concl fate label
  : > "$work/ondemand"
  if ! taken_back > "$work/taken" 2> "$work/taken.err"; then
    say "AWS did not list the machines it took back: $(tail -1 "$work/taken.err" | cut -c1-200)"; : > "$work/taken"
  fi
  while read -r runner pool iid; do
    read -r run job attempt <<< "$(awk -F'\t' -v r="$runner" '$5 == r { print $1, $2, $8; exit }' "$work/alljobs")"
    [ -n "$run" ] || continue
    name=$(awk -F'\t' -v r="$runner" '$5 == r { print $7; exit }' "$work/alljobs")
    if jq -e --argjson r "$run" --arg n "$name" '.reclaimed // [] | any(.run == $r and .name == $n)' "$L" > /dev/null; then continue; fi
    say "run $run: AWS took back the spot machine of its job \"$name\" ($runner, $iid): the job runs again on an on-demand machine once the run has ended"
    jq --argjson r "$run" --argjson j "$job" --argjson a "${attempt:-1}" --arg n "$name" --arg p "$pool" --arg rn "$runner" --arg i "$iid" --argjson now "$NOW" \
      '.reclaimed = ((.reclaimed // []) + [{run: $r, job: $j, attempt: $a, name: $n, pool: $p, runner: $rn, instance: $i, at: $now}] | .[-20:])' "$L" > "$L.new" \
      && mv "$L.new" "$L"
  done < "$work/taken"
  # each job recorded and not yet settled: once its run has ended (GitHub runs a job again only then), run again where it failed
  n=$(jq '.reclaimed // [] | length' "$L")
  i=0
  while [ "$i" -lt "$n" ]; do
    fate=""
    if ! jq -e --argjson i "$i" '.reclaimed[$i] | has("done")' "$L" > /dev/null \
        && read -r run job attempt at <<< "$(jq -r --argjson i "$i" '.reclaimed[$i] | "\(.run) \(.job) \(.attempt) \(.at)"' "$L")" \
        && gh api "repos/$REPO/actions/runs/$run" > "$work/run.json" 2> /dev/null; then
      name=$(jq -r --argjson i "$i" '.reclaimed[$i].name' "$L")
      read -r st ra <<< "$(jq -r '"\(.status) \(.run_attempt // 1)"' "$work/run.json")"
      if [ "$ra" != "$attempt" ]; then
        fate="run again with the run (attempt $ra)"
      elif [ "$st" != completed ]; then
        [ $((NOW - at)) -lt 86400 ] || fate="not run again: its run did not end in a day"
      else
        concl=$(gh api "repos/$REPO/actions/jobs/$job" 2> /dev/null | jq -r '.conclusion // ""') || concl=""
        if [ -z "$concl" ]; then
          :
        elif [ "$concl" != failure ]; then
          fate="not run again: the job ended $concl"
        elif jq -e --argjson r "$run" '.rerun // [] | index($r) != null' "$L" > /dev/null; then
          fate="run again with the run's failed jobs"
        elif [ "$DRY" = 1 ]; then
          say "(dry run) would run job $job (\"$name\") of run $run again, its pool's machine on-demand"
        elif gh api -X POST "repos/$REPO/actions/jobs/$job/rerun" > /dev/null; then
          fate="run again"; say "run $run: its job \"$name\", whose spot machine AWS took back, runs again on an on-demand machine"
        else
          fate="not run again: GitHub refused"; say "run $run: job $job (\"$name\") not run again: GitHub refused"
        fi
      fi
    fi
    if [ -n "$fate" ]; then
      jq --argjson i "$i" --arg f "$fate" --argjson now "$NOW" \
        '.reclaimed[$i].done = $f | if ($f | startswith("run again")) then .reclaimed[$i].rerun_at = $now else . end' "$L" > "$L.new" && mv "$L.new" "$L"
    fi
    i=$((i + 1))
  done
  # the pools whose machines start on-demand this pass: a job run again here in the last hour is queued for one
  jq -r --argjson now "$NOW" '.reclaimed // [] | .[] | select(.rerun_at != null and $now - .rerun_at < 3600) | "\(.run) \(.pool)"' "$L" \
    | while read -r run pool; do
        case $pool in aws-ci-cpu) label=ci-cpu ;; *) label=$pool ;; esac
        if awk -v r="$run" -v l="$label" '$1 == r && $2 == l { f = 1 } END { exit !f }' "$work/queued"; then echo "$pool"; fi
      done | sort -u > "$work/ondemand"
}
# A run whose every failed job died with its runner: its failed jobs run again, once (see the head of this file). Looked at every 3 minutes at most (the
# workflow's token makes 1,000 requests an hour); each run once, by the ledger's `lost`.
lost() { # ledger file
  local L=$1 run ids id fate all
  [ $((NOW - $(jq -r '.lost_at // 0' "$L"))) -ge 180 ] || return 0
  jq --argjson now "$NOW" '.lost_at = $now' "$L" > "$L.new" && mv "$L.new" "$L"
  gh api "repos/$REPO/actions/workflows/ci.yml/runs?status=failure&per_page=20" > "$work/failed-runs.json" 2> /dev/null || return 0
  jq -r --argjson now "$NOW" '.workflow_runs[] | select((.run_attempt // 1) == 1 and $now - (.updated_at | fromdateiso8601) < 3600) | .id' \
    "$work/failed-runs.json" > "$work/failed-runs" || return 0
  while read -r run; do
    if jq -e --argjson r "$run" '.lost // [] | any(.run == $r)' "$L" > /dev/null; then continue; fi
    ids=$(gh api "repos/$REPO/actions/runs/$run/jobs?filter=latest&per_page=100" \
      --jq '.jobs[] | select(.conclusion == "failure" and .name != "Fast gate" and .name != "Full tier" and .name != "CI result") | .id' 2> /dev/null) || continue
    all=0
    if [ -n "$ids" ]; then
      all=1
      for id in $ids; do died_with_runner "$REPO" "$id" || { all=0; break; }; done
    fi
    if [ "$all" = 0 ]; then
      fate="left: a job failed of itself"
    elif [ "$DRY" = 1 ]; then
      say "(dry run) would run the failed jobs of run $run again: each died with its runner"; continue
    elif gh api -X POST "repos/$REPO/actions/runs/$run/rerun-failed-jobs" > /dev/null; then
      fate="run again"; say "run $run: every job that failed died with its runner (a machine shut down or taken back mid-job): its failed jobs run again"
    else
      fate="not run again: GitHub refused"; say "run $run: its failed jobs, which died with their runners, not run again: GitHub refused"
    fi
    jq --argjson r "$run" --arg f "$fate" --argjson now "$NOW" '.lost = ((.lost // []) + [{run: $r, fate: $f, at: $now}] | .[-30:])' "$L" > "$L.new" \
      && mv "$L.new" "$L"
  done < "$work/failed-runs"
}

# The markets a machine of the pool is tried in, in order: on-demand alone while a job run again after AWS took back its spot machine waits for the pool
markets() { # pool
  if grep -qx -- "$1" "$work/ondemand" 2> /dev/null; then echo on-demand; else echo "$MARKETS"; fi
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
  local pool=$1 type ami os ud src name rid market mk subnet id disk quota=0
  type=$(pool_type "$pool"); ami=$(pool_ami "$pool"); os=$(pool_os "$pool"); mk=$(markets "$pool")
  if [ -z "$ami" ] || [ -z "$SUBNETS" ] || [ -z "$SG" ]; then say "$pool: no image, subnets or security group configured"; return 1; fi
  [ "$mk" = "$MARKETS" ] || say "$pool: on-demand: a job run again after AWS took back its spot machine waits for this pool"
  if [ "$DRY" = 1 ]; then say "(dry run) would start $type for $pool ($mk)"; echo dry-run; return 0; fi
  name="$pool-$(openssl rand -hex 4)"
  jit_config "$pool" "$name" > "$work/jit.json"
  rid=$(jq -r .runner.id "$work/jit.json")
  ud="$work/ud-$pool"
  if [ "$os" = windows ]; then src="$here/runner-windows.ps1"; disk=100; else src="$here/runner-linux.sh"; disk=80; fi
  ( umask 077; jq -r .encoded_jit_config "$work/jit.json" > "$work/jit.txt" )
  awk -v jitfile="$work/jit.txt" 'BEGIN { getline jit < jitfile } { gsub(/__JIT__/, jit); print }' "$src" \
    | sed -e "s|__NAME__|$name|g" -e "s|__IDLE_MIN__|$IDLE_MIN|g" -e "s|__HARD_MIN__|$HARD_MIN|g" > "$ud"
  rm -f "$work/jit.json" "$work/jit.txt"
  for market in $mk; do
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
        echo "$name $pool $(date +%s)" >> "$work/launched"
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
  # (AWS_CI=off is the owner's: no AWS machine for CI. The scaler leaves it so, starts nothing more and ends: runners.yml runs no scaler while it is off)
  if [ "$(getvar AWS_CI 2> /dev/null)" = off ]; then say "AWS_CI is off: left off, nothing started; the scaler ends"; OFF=1; return 0; fi
  # (the ledger is read once a run, and again before each write; a pass that cannot read it does nothing: next pass, again)
  if [ ! -s "$L" ]; then
    if ! load_ledger "$L"; then say "without the ledger, nothing is started, ended or written this pass"; return 1; fi
    local rc=0
    CUR=$(getvar AWS_CI) || rc=$?
    [ "$rc" = 0 ] || { CUR=""; [ "$rc" = 4 ] || say "AWS_CI not read: it is written this pass"; }
    WROTE=$NOW
  fi

  if ! instances > "$I" 2> "$work/aws.err"; then
    say "AWS: $(tail -1 "$work/aws.err")"
    jq --argjson now "$NOW" '.state = "fallback" | .why = "AWS refused the scaler" | .since = $now' "$L" > "$L.new" && mv "$L.new" "$L"
    [ "$CUR" = fallback ] || { setvar AWS_CI fallback; CUR=fallback; }
    write_ledger "$L" || true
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
  if queued_jobs; then
    mac_fallback "$L"
    reclaim "$L"
    lost "$L"
  else
    say "GitHub did not list the runs: nothing started or cancelled this pass"; : > "$work/queued"; : > "$work/alljobs"; echo 1 > "$work/active"
    : > "$work/ondemand"
  fi
  # (without the list of runners nothing is started or ended this pass: an empty list would read as every machine done)
  if ! gha api "repos/$REPO/actions/runners?per_page=100" --jq '.runners[] | select(.name | startswith("aws-")) | "\(.name) \(.status) \(.busy)"' > "$work/runners"; then
    say "GitHub did not list the runners: nothing started or ended this pass"; return 1
  fi
  cut -d' ' -f1 "$work/runners" | sed 's/$/ /' > "$work/runner-ids-all"
  local pool type rate q idle booting alive total need n rc fails=""
  total=$(jq '[.[] | select(.pool != null and (.state == "pending" or .state == "running"))] | length' "$I")
  for pool in $POOLS; do
    read -r q idle booting alive need <<< "$(pool_need "$pool")"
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
    if [ "$status" = offline ] && ! grep -q "^$name " "$work/launched" 2> /dev/null \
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
    if write_ledger "$L"; then
      WROTE=$NOW
      [ "$LEDGER_VAR" != AWS_CI_LEDGER ] || setvar AWS_CI "$state"
    fi
  fi
  say "spend: $(caps_text "$sp"); AWS_CI=$state; $(cat "$work/active") runs active"
}

case "${1:-tick}" in
  tick) tick ;;
  loop)
    end=$((NOW + ${2:-540}))
    while :; do
      FINAL=0 tick || true
      [ "${OFF:-0}" = 0 ] || break
      [ "${AWS_LOOP_IDLE:-0}" = 1 ] || [ "$(cat "$work/active" 2> /dev/null || echo 0)" -gt 0 ] || break
      [ $(($(date +%s) + 60)) -lt "$end" ] || break
      sleep 60
      NOW=$(date +%s)
    done
    # (the last write: only a ledger that was read, merged with the variable as it is now)
    if [ "${OFF:-0}" = 0 ] && [ -s "$work/ledger.json" ] && write_ledger "$work/ledger.json"; then
      [ "$LEDGER_VAR" != AWS_CI_LEDGER ] || setvar AWS_CI "$(jq -r '.state // "on"' "$work/ledger.json")"
    fi ;;
  launch)
    pool=${2:?pool}
    case " $POOLS " in *" $pool "*) ;; *) say "pool is one of: $POOLS"; exit 2 ;; esac
    L="$work/ledger.json"
    load_ledger "$L" || { say "refused: the ledger was not read, so the caps cannot be checked"; exit 3; }
    rate=$(price "$(pool_type "$pool")" "$(pool_os "$pool")")
    sp=$(spend "$L")
    if ! within "$sp" "$rate"; then say "refused: another hour of $pool (\$$rate) would pass a cap ($(caps_text "$sp"))"; exit 3; fi
    launch "$pool" ;;
  selftest)
    # (no AWS, no GitHub: made-up runs, jobs, ledgers and variables; ci.yml's Checks job runs it)
    REPO=owner/repo DRY=0 GETVAR_PAUSE=0
    bad() { say "selftest: $*"; exit 1; }
    got=$(jq -n '{workflow_runs: [
      {id: 1, path: ".github/workflows/ci.yml", event: "pull_request", head_repository: {full_name: "owner/repo", fork: false}},
      {id: 2, path: ".github/workflows/ci.yml", event: "pull_request", head_repository: {full_name: "someone/repo", fork: true}},
      {id: 3, path: ".github/workflows/ci.yml", event: "push", head_repository: {full_name: "owner/repo", fork: false}},
      {id: 4, path: ".github/workflows/tree.yml", event: "pull_request", head_repository: {full_name: "owner/repo", fork: true}},
      {id: 5, path: ".github/workflows/gpu.yml", event: "push", head_repository: {full_name: "owner/repo", fork: false}}]}' | own_runs | cut -d' ' -f1 | tr '\n' ' ')
    [ "$got" = "1 3 " ] || bad "the run filter kept '$got', not '1 3 '"
    d=$(jq -nr --argjson t "$NOW" '$t | strftime("%Y-%m-%d")')
    # (CI $0.20 under its day's cap: refused; the account's month at $580 with CI well under its caps: refused too)
    echo "{\"days\":{\"$d\":30},\"tags\":{\"$d\":{\"glyd-ci\":$((CAP_DAY - 1)).8,\"glyd-dev\":5}},\"ce\":{\"days\":{\"$d\":3}}}" > "$work/l.json"
    sp=$(spend "$work/l.json")
    [ "$sp" = "30 $((CAP_DAY - 1)).8 $((CAP_DAY - 1)).8" ] || bad "spend '$sp'"
    if within "$sp" "$(price c7i.2xlarge linux)"; then bad "CI \$0.20 under its day's cap did not refuse a launch"; fi
    echo "{\"days\":{\"$d\":10},\"tags\":{\"$d\":{\"glyd-ci\":1}},\"ce\":{\"days\":{\"$d\":$((CAP_MONTH - 20))}}}" > "$work/l.json"
    if within "$(spend "$work/l.json")" 25; then bad "the account \$20 under its month's cap did not refuse"; fi
    # (Starlings, a budget of its own, is not in Glyd's cap however much it spends)
    jq -n --arg d "$d" '{days: {($d): 10}, tags: {($d): {"glyd-ci": 2, starlings: 900}}, ce: {days: {($d): 10}, account: {($d): 910}}}' > "$work/l.json"
    within "$(spend "$work/l.json")" 1 || bad "Starlings' spend counted in Glyd's cap"
    # (a day the ledger lost: Cost Explorer's CI share counts)
    jq -n --arg d "$d" '{tags: {($d): {"glyd-ci": 1}}, ce: {ci: {($d): 4.5}}}' > "$work/l.json"
    [ "$(spend "$work/l.json")" = "0 4.5 4.5" ] || bad "Cost Explorer's CI share not counted: $(spend "$work/l.json")"

    # The variables, made up: $fx/vars/NAME (NAME.fail: GitHub refuses it), each write a line in $fx/writes; GitHub's API: $fx/runs.json, $fx/jobs/RUN.json,
    # each POST a line in $fx/calls
    fx="$work/fx"; mkdir -p "$fx/vars" "$fx/jobs"; : > "$fx/writes"; : > "$fx/calls"
    gha() {
      if [ "$1" = api ] && [[ "$2" == repos/owner/repo/actions/variables/* ]]; then
        if [ -e "$fx/vars/${2##*/}.fail" ]; then echo "gh: Server Error (HTTP 502)" >&2; return 1; fi
        if [ -e "$fx/vars/${2##*/}" ]; then cat "$fx/vars/${2##*/}"; echo; return 0; fi
        echo "gh: Not Found (HTTP 404)" >&2; return 1
      fi
      if [ "$1 $2" = "variable set" ]; then printf '%s' "$7" > "$fx/vars/$3"; echo "$3" >> "$fx/writes"; return 0; fi
      bad "gha $*"
    }
    gh() {
      case "$*" in
        *"runs?status=queued"*) echo '{"workflow_runs": []}' ;;
        *"runs?status=in_progress"*) cat "$fx/runs.json" ;;
        "api -X POST repos/owner/repo/actions/jobs/"*) echo "job ${4#repos/owner/repo/actions/jobs/}" >> "$fx/calls" ;;
        "api -X POST "*) echo "${4##*/runs/}" >> "$fx/calls" ;;
        # (a run's failed jobs' ids, $fx/failed-RUN; a job's annotations, $fx/ann-ID (JSON; none: []); the failed runs, $fx/failed-runs.json)
        *"workflows/ci.yml/runs?status=failure"*) cat "$fx/failed-runs.json" ;;
        "api repos/owner/repo/actions/runs/"*"/jobs?filter=latest"*) r=${2#repos/owner/repo/actions/runs/}; cat "$fx/failed-${r%%/*}" ;;
        "api repos/owner/repo/check-runs/"*)
          r=${2#repos/owner/repo/check-runs/}; r=${r%%/*}
          if [ -e "$fx/ann-$r.fail" ]; then echo "gh: Server Error (HTTP 502)" >&2; return 1; fi
          cat "$fx/ann-$r" 2> /dev/null || echo '[]' ;;
        # (a run's status and attempt, $fx/run-ID.json; a job's conclusion and steps, $fx/job-ID.json)
        "api repos/owner/repo/actions/runs/"*) cat "$fx/run-${2##*/}.json" ;;
        # (a job's log, $fx/log-ID, as gh 2.106 gives it: one with terminal escape sequences only with --allow-escape-sequences; as gh 2.46, $fx/gh-old:
        # that flag unknown)
        "api --allow-escape-sequences repos/owner/repo/actions/jobs/"*/logs)
          if [ -e "$fx/gh-old" ]; then echo "unknown flag: --allow-escape-sequences" >&2; return 1; fi
          cat "$fx/log-$(basename "$(dirname "$3")")" 2> /dev/null ;;
        "api repos/owner/repo/actions/jobs/"*/logs)
          if [ ! -e "$fx/gh-old" ] && grep -q $'\033' "$fx/log-$(basename "$(dirname "$2")")" 2> /dev/null; then
            echo "the response contains terminal escape sequences; pass --allow-escape-sequences to output it anyway" >&2; return 1
          fi
          cat "$fx/log-$(basename "$(dirname "$2")")" 2> /dev/null ;;
        "api repos/owner/repo/actions/jobs/"*) cat "$fx/job-${2##*/}.json" ;;
        *) bad "gh $*" ;;
      esac
    }
    runs() { jq -n --arg ids "$*" '{workflow_runs: [$ids | split(" ")[] | {id: tonumber, path: ".github/workflows/ci.yml", event: "push",
      updated_at: "2026-12-09T01:07:00Z", head_repository: {full_name: "owner/repo", fork: false}}]}' > "$fx/runs.json"; }
    job() { # run id status seconds-queued runner labels name [the run's attempt]
      jq -nc --argjson r "$1" --argjson i "$2" --arg s "$3" --arg c "$(jq -nr --argjson t "$((NOW - $4))" '$t | todate')" --arg rn "$5" --arg l "$6" --arg n "$7" \
        --argjson a "${8:-1}" '{run_id: $r, id: $i, status: $s, created_at: $c, runner_name: (if $rn == "" then null else $rn end), labels: ($l | split(",")),
          name: $n, run_attempt: $a}'
    }
    jobs() { jq -s '{total_count: length, jobs: .}' > "$fx/jobs/$1.json"; }
    export JOBS_FROM="$fx/jobs"

    # The ledger: one GitHub did not give is not read, and nothing is written over it; one that it gives is merged, each day's higher count kept
    LEDGER_VAR=TEST_LEDGER
    jq -n --arg d "$d" '{days: {($d): 7}, tags: {($d): {"glyd-ci": 5}}, ce: {at: 1}}' > "$fx/vars/TEST_LEDGER"; touch "$fx/vars/TEST_LEDGER.fail"
    if load_ledger "$work/read.json" 2> /dev/null || [ -e "$work/read.json" ]; then bad "a ledger GitHub did not give was read"; fi
    jq -n --arg d "$d" '{days: {($d): 3}, tags: {($d): {"glyd-ci": 2, "glyd-dev": 1}}}' > "$work/l.json"
    if write_ledger "$work/l.json" 2> /dev/null || [ -s "$fx/writes" ]; then bad "a ledger that was not read was written over"; fi
    rm "$fx/vars/TEST_LEDGER.fail"
    write_ledger "$work/l.json" 2> /dev/null || bad "a ledger that was read was not written"
    [ "$(spend "$fx/vars/TEST_LEDGER")" = "7 5 5" ] && jq -e --arg d "$d" '.tags[$d]["glyd-dev"] == 1' "$fx/vars/TEST_LEDGER" > /dev/null \
      || bad "the written ledger lost a day's count: $(cat "$fx/vars/TEST_LEDGER")"
    rm "$fx/vars/TEST_LEDGER"
    if load_ledger "$work/read.json" 2> /dev/null; then bad "a ledger that is not set was begun again without AWS_LEDGER_NEW"; fi

    # The over-start (2026-12-09): three Windows jobs queued, three machines started; a minute later two have taken theirs and the run's updated_at
    # has not changed: one job is queued and one machine is starting, so nothing more is started (the jobs were counted as queued, and two more started)
    runs 7
    { job 7 71 queued 300 "" self-hosted,aws-windows-x64 "Windows (a)"; job 7 72 queued 300 "" self-hosted,aws-windows-x64 "Windows (b)"
      job 7 73 queued 300 "" self-hosted,aws-windows-x64 "Windows (c)"; job 7 74 in_progress 400 glyd-pc-cpu-1 self-hosted,ci-cpu "Build & Test"; } | jobs 7
    : > "$work/runners"; : > "$work/runner-ids-all"; : > "$work/launched"; echo '[]' > "$work/inst.json"
    queued_jobs 2> "$work/selftest.err" || bad "the jobs were not listed: $(cat "$work/selftest.err")"
    [ "$(pool_need aws-windows-x64)" = "3 0 0 0 3" ] || bad "three queued Windows jobs: $(pool_need aws-windows-x64), not '3 0 0 0 3'"
    jq -n --argjson t "$NOW" '[range(3) as $i | {id: "i-\($i)", type: "c7i.2xlarge", os: "windows", state: "running", launch: $t, pool: "aws-windows-x64",
      runner: ("aws-windows-x64-" + ("abc" | .[$i:$i + 1])), project: "glyd-ci", rate: 0.745}]' > "$work/inst.json"
    NOW=$((NOW + 60))
    { job 7 71 in_progress 360 aws-windows-x64-a self-hosted,aws-windows-x64 "Windows (a)"; job 7 72 in_progress 360 aws-windows-x64-b self-hosted,aws-windows-x64 "Windows (b)"
      job 7 73 queued 360 "" self-hosted,aws-windows-x64 "Windows (c)"; job 7 74 in_progress 460 glyd-pc-cpu-1 self-hosted,ci-cpu "Build & Test"
      job 7 75 queued 360 glyd-pc-cpu-2 self-hosted,ci-cpu "Lint"; } | jobs 7
    printf 'aws-windows-x64-a online true\naws-windows-x64-b online true\naws-windows-x64-c offline false\n' > "$work/runners"
    cut -d' ' -f1 "$work/runners" | sed 's/$/ /' > "$work/runner-ids-all"
    queued_jobs 2> "$work/selftest.err" || bad "the jobs were not listed: $(cat "$work/selftest.err")"
    [ "$(pool_need aws-windows-x64)" = "1 0 1 3 0" ] || bad "two of three Windows jobs taken, one machine starting: $(pool_need aws-windows-x64), not '1 0 1 3 0'"
    [ "$(pool_need aws-ci-cpu)" = "0 0 0 0 0" ] || bad "a job a PC runner has taken, still queued: $(pool_need aws-ci-cpu), not '0 0 0 0 0'"
    # (a machine this process started that AWS does not list yet is starting too)
    echo "aws-windows-x64-d aws-windows-x64 $NOW" > "$work/launched"; echo "aws-windows-x64-d offline false" >> "$work/runners"
    cut -d' ' -f1 "$work/runners" | sed 's/$/ /' > "$work/runner-ids-all"
    [ "$(pool_need aws-windows-x64)" = "1 0 2 3 -1" ] || bad "a machine AWS does not list yet: $(pool_need aws-windows-x64), not '1 0 2 3 -1'"
    # (no run changed and none has a job queued: no request at all, where GNU xargs asked GitHub for the jobs of run "" each time)
    runs; queued_jobs 2> "$work/selftest.err" || bad "no runs: $(cat "$work/selftest.err")"
    [ ! -s "$work/selftest.err" ] && [ ! -s "$work/queued" ] || bad "no runs, yet: $(cat "$work/selftest.err" "$work/queued")"

    # The sleeping Mac: run 100's macOS job has waited 11 minutes with nothing else of the run running (its `Full tier` waits for it): moved; 101's
    # Windows job still runs, 102's macOS job has waited 5 minutes, 103's has been taken by the Mac: not moved
    runs 100 101 102 103
    { job 100 1001 completed 2000 glyd-pc-cpu-1 self-hosted,ci-cpu "Build & Test"; job 100 1002 queued 660 "" self-hosted,glyd-mac "macOS (release build)"
      job 100 1003 queued 30 "" self-hosted,ci-light "Full tier"; } | jobs 100
    { job 101 1011 in_progress 2000 aws-windows-x64-a self-hosted,aws-windows-x64 "Windows"; job 101 1012 queued 660 "" self-hosted,glyd-mac "macOS"; } | jobs 101
    { job 102 1021 completed 2000 glyd-pc-cpu-1 self-hosted,ci-cpu "Build & Test"; job 102 1022 queued 300 "" self-hosted,glyd-mac "macOS"; } | jobs 102
    { job 103 1031 completed 2000 glyd-pc-cpu-1 self-hosted,ci-cpu "Build & Test"; job 103 1032 queued 660 glyd-mac-1 self-hosted,glyd-mac "macOS"; } | jobs 103
    queued_jobs 2> "$work/selftest.err" || bad "the jobs were not listed: $(cat "$work/selftest.err")"
    [ "$(mac_stuck "$work/alljobs" | tr '\n' ' ')" = "100 " ] || bad "the Mac's waiting runs: '$(mac_stuck "$work/alljobs" | tr '\n' ' ')', not '100 '"
    seq 1 20 | paste -sd ' ' - > "$fx/vars/MACOS_FALLBACK"; echo '{}' > "$work/l.json"
    mac_fallback "$work/l.json" 2> /dev/null
    [ "$(cat "$fx/vars/MACOS_FALLBACK")" = "$(seq 2 20 | paste -sd ' ' -) 100" ] || bad "MACOS_FALLBACK: '$(cat "$fx/vars/MACOS_FALLBACK")'"
    [ "$(cat "$fx/calls")" = "100/cancel" ] && jq -e '.rerun == [100]' "$work/l.json" > /dev/null \
      || bad "run 100 not cancelled to run again: calls '$(cat "$fx/calls")', ledger $(cat "$work/l.json")"
    mac_fallback "$work/l.json" 2> /dev/null
    [ "$(cat "$fx/calls")" = "100/cancel" ] || bad "a run moved off the Mac once was cancelled again"

    # The spot machine taken back (2026-12-09: the Windows job's machine ended `instance-terminated-no-capacity` and the job failed as "the self-hosted
    # runner lost communication"): run 300's Windows job ran on aws-windows-x64-s1, which AWS took back; run 301's on aws-windows-x64-s2, which ended
    # itself. Recorded while the run goes on, not run again before it ends; run again once it has ended with the job failed; its pool's next machine
    # on-demand while the job waits, another pool's spot first; lost again, not run again (once).
    MARKETS="spot on-demand"
    aws() { case "$*" in *"Name=instance-lifecycle,Values=spot"*) cat "$fx/taken.json" ;; *) bad "aws $*" ;; esac; }
    taken() { # runner ... (each a spot machine AWS took back; aws-windows-x64-s2 ended itself)
      jq -n --arg r "$*" '{Reservations: [{Instances: ([$r | split(" ")[] | {InstanceId: ("i-" + .), StateReason: {Code: "Server.SpotInstanceTermination"},
        Tags: [{Key: "Pool", Value: "aws-windows-x64"}, {Key: "Runner", Value: .}]}] + [{InstanceId: "i-s2", StateReason: {Code: "Client.InstanceInitiatedShutdown"},
        Tags: [{Key: "Pool", Value: "aws-windows-x64"}, {Key: "Runner", Value: "aws-windows-x64-s2"}]}])}]}' > "$fx/taken.json"
    }
    taken aws-windows-x64-s1
    runs 300 301; : > "$fx/calls"; echo '{}' > "$work/l.json"
    { job 300 3001 in_progress 900 aws-windows-x64-s1 self-hosted,aws-windows-x64 "Windows x86_64 (release build)"
      job 300 3002 queued 30 "" self-hosted,ci-light "CI result"; } | jobs 300
    { job 301 3011 in_progress 900 aws-windows-x64-s2 self-hosted,aws-windows-x64 "Windows x86_64 (release build)"; } | jobs 301
    # (the job has failed already, its run goes on: GitHub runs a job again only once its run has ended)
    echo '{"status": "in_progress", "run_attempt": 1}' > "$fx/run-300.json"; echo '{"conclusion": "failure"}' > "$fx/job-3001.json"
    queued_jobs 2> "$work/selftest.err" || bad "the jobs were not listed: $(cat "$work/selftest.err")"
    reclaim "$work/l.json" 2> /dev/null
    jq -e '.reclaimed | length == 1 and .[0].run == 300 and .[0].job == 3001 and .[0].pool == "aws-windows-x64" and (.[0] | has("done") | not)' "$work/l.json" > /dev/null \
      || bad "the job whose spot machine was taken back not recorded (or another with it): $(jq -c .reclaimed "$work/l.json")"
    [ ! -s "$fx/calls" ] || bad "a job run again before its run ended: $(cat "$fx/calls")"
    echo '{"status": "completed", "run_attempt": 1}' > "$fx/run-300.json"
    reclaim "$work/l.json" 2> /dev/null
    [ "$(cat "$fx/calls")" = "job 3001/rerun" ] && jq -e '.reclaimed | length == 1 and .[0].done == "run again" and .[0].rerun_at != null' "$work/l.json" > /dev/null \
      || bad "the failed job of an ended run not run again once: calls '$(cat "$fx/calls")', $(jq -c .reclaimed "$work/l.json")"
    # (the job run again waits for a machine: its pool's starts on-demand, the others' spot first)
    rm -f "$work/jobs/"*
    { job 300 3003 queued 30 "" self-hosted,aws-windows-x64 "Windows x86_64 (release build)" 2; } | jobs 300
    echo '{"status": "in_progress", "run_attempt": 2}' > "$fx/run-300.json"
    queued_jobs 2> "$work/selftest.err" || bad "the jobs were not listed: $(cat "$work/selftest.err")"
    reclaim "$work/l.json" 2> /dev/null
    [ "$(markets aws-windows-x64)" = on-demand ] && [ "$(markets aws-linux-x64)" = "spot on-demand" ] \
      || bad "markets while the job run again waits: windows '$(markets aws-windows-x64)', linux '$(markets aws-linux-x64)'"
    # (its machine taken back too: left failed)
    rm -f "$work/jobs/"*; taken aws-windows-x64-s1 aws-windows-x64-s3
    { job 300 3004 in_progress 600 aws-windows-x64-s3 self-hosted,aws-windows-x64 "Windows x86_64 (release build)" 2; } | jobs 300
    echo '{"status": "completed", "run_attempt": 2}' > "$fx/run-300.json"; echo '{"conclusion": "failure"}' > "$fx/job-3004.json"
    queued_jobs 2> "$work/selftest.err" || bad "the jobs were not listed: $(cat "$work/selftest.err")"
    reclaim "$work/l.json" 2> /dev/null; reclaim "$work/l.json" 2> /dev/null
    [ "$(cat "$fx/calls")" = "job 3001/rerun" ] && [ "$(jq '.reclaimed | length' "$work/l.json")" = 1 ] && [ "$(markets aws-windows-x64)" = "spot on-demand" ] \
      || bad "a job lost twice was run again twice: calls '$(cat "$fx/calls")', $(jq -c .reclaimed "$work/l.json")"
    # (a run run again by other means before its job was settled, by hand or with its failed jobs: not run again here)
    echo '{}' > "$work/l.json"; : > "$fx/calls"; rm -f "$work/jobs/"*; taken aws-windows-x64-s1
    { job 300 3001 in_progress 900 aws-windows-x64-s1 self-hosted,aws-windows-x64 "Windows x86_64 (release build)"; } | jobs 300
    echo '{"status": "in_progress", "run_attempt": 1}' > "$fx/run-300.json"
    queued_jobs 2> "$work/selftest.err" || bad "the jobs were not listed: $(cat "$work/selftest.err")"
    reclaim "$work/l.json" 2> /dev/null
    echo '{"status": "completed", "run_attempt": 2}' > "$fx/run-300.json"
    reclaim "$work/l.json" 2> /dev/null
    [ ! -s "$fx/calls" ] && jq -e '.reclaimed[0].done | startswith("run again with the run")' "$work/l.json" > /dev/null \
      || bad "a run run again by other means had its job run again too: calls '$(cat "$fx/calls")', $(jq -c .reclaimed "$work/l.json")"

    # The jobs that died with their runners (2026-12-10: tests-b's machine shut down mid-job, "The runner has received a shutdown signal", and main was
    # marked red): run 400, its one failed job dead so (its log says), has its failed jobs run again; run 401, one dead and one failed of itself, and
    # run 402, at its second attempt, are not; run 403, its machine lost (the annotation says), is; each once.
    jq -n --argjson t "$NOW" '{workflow_runs: [
      {id: 400, run_attempt: 1, updated_at: ($t - 60 | todate)}, {id: 401, run_attempt: 1, updated_at: ($t - 60 | todate)},
      {id: 402, run_attempt: 2, updated_at: ($t - 60 | todate)}, {id: 403, run_attempt: 1, updated_at: ($t - 120 | todate)},
      {id: 404, run_attempt: 1, updated_at: ($t - 7200 | todate)}]}' > "$fx/failed-runs.json"
    printf '4001\n' > "$fx/failed-400"; printf '4011\n4012\n' > "$fx/failed-401"; printf '4021\n' > "$fx/failed-402"; printf '4031\n' > "$fx/failed-403"
    for j in 4001 4011 4021; do echo "##[error]The runner has received a shutdown signal. This can happen when the runner service is stopped" > "$fx/log-$j"; done
    echo "tests failed" > "$fx/log-4012"; jq -n '[{message: "The self-hosted runner: aws-ci-cpu-1 lost communication with the server."}]' > "$fx/ann-4031"
    : > "$fx/calls"; echo '{}' > "$work/l.json"
    lost "$work/l.json" 2> /dev/null
    [ "$(sort "$fx/calls" | tr '\n' ' ')" = "400/rerun-failed-jobs 403/rerun-failed-jobs " ] \
      && jq -e '[.lost[] | "\(.run) \(.fate)"] == ["400 run again", "401 left: a job failed of itself", "403 run again"]' "$work/l.json" > /dev/null \
      || bad "the runs whose jobs died with their runners: calls '$(cat "$fx/calls")', $(jq -c .lost "$work/l.json")"
    NOW=$((NOW + 200)); lost "$work/l.json" 2> /dev/null
    [ "$(wc -l < "$fx/calls" | tr -d ' ')" = 2 ] || bad "a run whose jobs died with their runners was run again twice: $(cat "$fx/calls")"

    # Run 48555046481 (2026-12-10, tests-a of 4ee98dab12, its spot machine taken back at 13:25 UTC) as GitHub gave it: the job `failure`, the step it was
    # on `cancelled`, the rest skipped; its one annotation "The operation was canceled."; its log, colour codes and all, with the shutdown signal, which
    # gh 2.106 gives only with --allow-escape-sequences. It opened the rolling issue. Run 405 is it; 406 the same with its log not to be had (its record
    # says it); 407 a job past its time limit (the same steps; its annotation says so): left; 408 a job whose step failed as its machine went down
    # (exit 143), its log alone saying the shutdown signal. With gh 2.106 and with gh 2.46 (no such flag).
    lostjob() { # id step-conclusion annotation...
      local id=$1 st=$2; shift 2
      jq -n --arg st "$st" '{conclusion: "failure", steps: [{name: "Set up job", conclusion: "success"}, {name: "Run actions/checkout", conclusion: "success"},
        {name: "The engine'"'"'s tests, part a (the development build)", conclusion: $st}, {name: "The engine'"'"'s tests, part b", conclusion: "skipped"},
        {name: "Complete job", conclusion: "success"}]}' > "$fx/job-$id.json"
      printf '%s\n' "$@" | jq -R . | jq -s 'map({message: .})' > "$fx/ann-$id"
    }
    lostjob 4051 cancelled "The operation was canceled."; lostjob 4061 cancelled "The operation was canceled."
    lostjob 4071 cancelled "The job running on runner aws-ci-cpu-1 has exceeded the maximum execution time of 30 minutes." "The operation was canceled."
    lostjob 4081 failure "Process completed with exit code 143."
    for j in 4051 4071 4081; do
      printf '2026-12-10T13:25:10.7620885Z test logits::tests::mistral_noise_floor ... \033[33mignored\033[0m\n' > "$fx/log-$j"
      printf '2026-12-10T13:25:14.4147467Z ##[error]The runner has received a shutdown signal. This can happen when the runner service is stopped\n' >> "$fx/log-$j"
      printf '2026-12-10T13:25:17.8152484Z ##[error]The operation was canceled.\n' >> "$fx/log-$j"
    done
    sed -i.bak '/shutdown signal/d' "$fx/log-4071"
    for v in 2.106 2.46; do
      [ "$v" = 2.46 ] && touch "$fx/gh-old"
      jq -n --argjson t "$NOW" '{workflow_runs: [{id: 405, run_attempt: 1, updated_at: ($t - 60 | todate)}, {id: 406, run_attempt: 1, updated_at: ($t - 60 | todate)},
        {id: 407, run_attempt: 1, updated_at: ($t - 60 | todate)}, {id: 408, run_attempt: 1, updated_at: ($t - 60 | todate)}]}' > "$fx/failed-runs.json"
      for r in 405 406 407 408; do echo "${r}1" > "$fx/failed-$r"; done
      : > "$fx/calls"; echo '{}' > "$work/l.json"
      lost "$work/l.json" 2> /dev/null
      [ "$(sort "$fx/calls" | tr '\n' ' ')" = "405/rerun-failed-jobs 406/rerun-failed-jobs 408/rerun-failed-jobs " ] \
        && jq -e '[.lost[] | "\(.run) \(.fate)"] == ["405 run again", "406 run again", "407 left: a job failed of itself", "408 run again"]' "$work/l.json" > /dev/null \
        || bad "gh $v: run 48555046481's shape and its kin: calls '$(cat "$fx/calls")', $(jq -c .lost "$work/l.json")"
      # (the record alone, with no annotation read: not enough, as a job past its time limit has the same steps)
      touch "$fx/ann-4061.fail"
      if died_with_runner owner/repo 4061 2> /dev/null; then bad "gh $v: a job's record alone, its annotations not read, was taken for a lost machine"; fi
      rm "$fx/ann-4061.fail"
    done
    rm -f "$fx/gh-old"
    say "selftest: a fork's pull request is not served; a launch is refused \$0.20 under CI's day cap and near Glyd's month cap; Starlings is not counted;" \
      "a ledger not read is never written, one read keeps each day's higher count; a taken job is not counted as queued; a run whose macOS job waited" \
      "10 minutes is listed in MACOS_FALLBACK, cancelled and run again, once; a job whose spot machine AWS took back is recorded, run again once its run" \
      "has ended, on an on-demand machine, once; a run whose every failed job died with its runner has its failed jobs run again, once, run" \
      "48555046481's shape among them (by its record, and by its log with gh 2.106 and 2.46), and not a job past its time limit" ;;
  status)
    L="$work/ledger.json"
    load_ledger "$L" || echo '{}' > "$L"
    echo "AWS_CI=$(getvar AWS_CI || echo unset)  spend: $(caps_text "$(spend "$L")")"
    jq -r '"ledger: last pass \(.tick // 0 | todate), state \(.state // "-") \(.why // "")"' "$L"
    jq -r '.reclaimed // [] | .[] | "taken back: run \(.run)'"'"'s \(.name) (\(.runner), \(.instance)) at \(.at | todate): \(.done // "waits for its run to end")"' "$L"
    aws ec2 describe-instances --filters Name=tag:Project,Values=glyd-ci Name=instance-state-name,Values=pending,running,stopping,shutting-down \
      --query 'Reservations[].Instances[].[InstanceId,InstanceType,State.Name,LaunchTime,Tags[?Key==`Pool`]|[0].Value,Tags[?Key==`Market`]|[0].Value]' --output text
    gha api "repos/$REPO/actions/runners?per_page=100" --jq '.runners[] | select(.name | startswith("aws-")) | "\(.name) \(.status) busy=\(.busy)"' ;;
  *) sed -n '2,13p' "$0"; exit 2 ;;
esac
