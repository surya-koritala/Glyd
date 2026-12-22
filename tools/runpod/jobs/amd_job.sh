#!/usr/bin/env bash
# AMD bring-up: one session on a rented Radeon or Instinct machine. The engine's AMD build from a tar of the branch, its own checks of every kind of layer against the
# CPU reference, the logits fixtures, and one small model answered, held to the CUDA run's numbers and timed.
# The machine: Ubuntu 22.04 or 24.04 with ROCm 7, /dev/kfd and /dev/dri usable, 60 GB of disk and 32 GB of RAM.
#   git archive -o amd_src.tar HEAD                                       (in the repository)
#   scp -P PORT tools/runpod/jobs/amd_job.sh amd_src.tar USER@HOST: && ssh -p PORT USER@HOST 'nohup bash amd_job.sh > job.log 2>&1 &'
#   once ~/results/DONE is there: scp -P PORT USER@HOST:results.tar.gz . ; and end the machine.
# Beside it, if there: ref.json, `glyd quality MODEL --out ref.json` of an NVIDIA GPU, which this card's own is held to.
# MAX_MIN (default 150): the job's own cap: a step that would not end in time is cut or skipped, and the results are packed whatever happens. MODEL (default
# ibm-granite/granite-4.2-3b:penguin). GLYD_HIP_ARCHS: the targets (default: the first the machine's GPU names).
# ~/results: summary.txt (read it first), system.txt, build.log, one .txt a check, bench.json, quality.json.
set -u
R=$HOME/results; mkdir -p "$R"; cd "$HOME" || exit 1
T0=$(date +%s); MAX_MIN=${MAX_MIN:-150}; MODEL=${MODEL:-ibm-granite/granite-4.2-3b:penguin}
trap 'tar -czf "$HOME/results.tar.gz" -C "$HOME" results 2> /dev/null; touch "$R/DONE"' EXIT
exec 3>&1  # (the job's own output: log lines go there and to summary.txt, never into a step's redirected log)
log() { echo "$(date -u +%T) $*" | tee -a "$R/summary.txt" >&3; }
left() { echo $((MAX_MIN * 60 - ($(date +%s) - T0))); }
# step NAME SECONDS CMD...: a step under a time limit, never past the cap (skipped with less than 2 minutes left), its output in NAME.txt and its exit status logged
step() {
    local n=$1 s=$2 rc l; shift 2
    l=$(left)
    if [ "$l" -lt 120 ]; then log "$n: skipped (the cap)"; return 99; fi
    [ "$s" -gt $((l - 60)) ] && s=$((l - 60))
    timeout "$s" "$@" > "$R/$n.txt" 2>&1; rc=$?
    log "$n: exit $rc$([ $rc = 124 ] && echo ' (timed out)'); $(grep -v '^[[:space:]]*$' "$R/$n.txt" | tail -1 | cut -c1-200)"
    return $rc
}
RP=${ROCM_PATH:-$(ls -d /opt/rocm /opt/rocm-[0-9]* 2> /dev/null | head -1)}
export PATH=$RP/bin:$HOME/.cargo/bin:$PATH LD_LIBRARY_PATH=$RP/lib:${LD_LIBRARY_PATH:-} GLYD_NO_UPDATE_CHECK=1

# ---- the machine
as_root() { if [ "$(id -u)" = 0 ]; then "$@"; elif sudo -n true 2> /dev/null; then sudo "$@"; else return 1; fi; }
{
    head -3 /etc/os-release; uname -r; cat "$RP/.info/version" 2> /dev/null; hipcc --version 2>&1 | head -3
    rocminfo 2>&1 | grep -E "Marketing Name|Name: +gfx|Compute Unit|Wavefront Size" | head -12; ls -l /dev/kfd /dev/dri 2>&1
    id; nproc; free -g | head -2; df -h "$HOME" | tail -1
} > "$R/system.txt" 2>&1
ARCH=${GLYD_HIP_ARCHS:-$(rocminfo 2> /dev/null | grep -oE -m1 "gfx(1[12][0-9]{2}|9[45]0|942)")}
log "machine: $(rocminfo 2> /dev/null | grep 'Marketing Name' | grep -vi 'cpu\|ryzen\|epyc\|xeon' | head -1 | sed 's/.*Name: *//'), $ARCH, ROCm $(cut -d- -f1 "$RP/.info/version" 2> /dev/null), $(nproc) threads"
[ -n "$ARCH" ] || { log "stop: rocminfo names no GPU this is written for (set GLYD_HIP_ARCHS, and see system.txt)"; exit 1; }
[ -r /dev/kfd ] && [ -w /dev/kfd ] || { log "stop: /dev/kfd is not usable by $(id -un) (the render and video groups, or the container's --device flags)"; exit 1; }
command -v cc > /dev/null || { as_root apt-get update -qq && as_root apt-get install -y -qq build-essential curl ca-certificates; } > "$R/apt.log" 2>&1
command -v cc > /dev/null || { log "stop: no C compiler and no way to install one"; exit 1; }
command -v cargo > /dev/null || step rustup 600 sh -c 'curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal' || exit 1

# ---- the build, and the table of HIP's functions against this ROCm's own
rm -rf src && mkdir -p src && tar -xf amd_src.tar -C src || { log "stop: amd_src.tar did not unpack"; exit 1; }
cd "$HOME/src" || exit 1
ROCM_PATH=$RP step hip-table 120 bash scripts/check_hip_runtime.sh
step build 3000 env GLYD_HIP=1 GLYD_HIP_ARCHS="$ARCH" HIPCC="$RP/bin/hipcc" cargo build --release -p glyd-engine --bin glyd-engine || exit 1
E=$HOME/src/target/release/glyd-engine; cd "$HOME" || exit 1

# ---- the checks on the card: every kind of layer against the CPU reference, then the cache, the experts, several users
step doctor 120 "$E" doctor
step kindcheck 2400 "$E" kindcheck
step roundcheck 900 "$E" roundcheck dense
step keepcheck 900 "$E" keepcheck dense
step moecheck 1200 "$E" moecheck
step usercheck 900 "$E" usercheck dense --users 4 --level penguin
step logitscheck 2400 "$E" logitscheck --fixtures "$HOME/src/glyd-engine/tests/logits"

# ---- a real model
step pull 1200 "$E" pull "$MODEL"
step answer 600 "$E" run "$MODEL" --prompt "What is 17 + 25? Answer with the number only." --no-think
step bench 1200 "$E" bench "$MODEL" --out "$R/bench.json"
step quality 2400 "$E" quality "$MODEL" --out "$R/quality.json"
[ -s "$HOME/ref.json" ] && step against-cuda 120 "$E" quality --card "$HOME/ref.json" "$R/quality.json"
log "done in $((($(date +%s) - T0) / 60)) min"
