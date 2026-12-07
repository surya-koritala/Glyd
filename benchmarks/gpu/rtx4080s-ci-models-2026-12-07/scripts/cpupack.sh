#!/bin/bash
# The CPU pack action's commands (.github/actions/cpu-pack/action.yml) for the workflow's default model, in a container with no GPU:
# intake of the checkpoint's headers by the Hub (an empty Hub cache, as CI's), then the pack at the default level and the verify, from the
# download made by pull.sh (pinned: refs/main holds the revision).
set -uo pipefail
W=${W:?the work directory on the machine}
MODEL=LiquidAI/LFM3-1.7B REV=f382538cba9c99c6706a608e91c567c7b530b751 LAYOUT=${LAYOUT:-i6}
mkdir -p $W/out
{
  echo "== cpu pack $MODEL $REV layout $LAYOUT $(date -u +%FT%TZ)"
  docker run --rm --name cimodels-cpupack --memory=16g --memory-swap=16g -v $W:/w -e HOME=/w/home -e HF_HUB_DISABLE_TELEMETRY=1 -e MODEL=$MODEL -e REV=$REV -e LAYOUT=$LAYOUT nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '
    E=/w/target/release/glyd-engine G=/w/target/release/glyd-gpu
    mkdir -p /w/home /w/cpupack && cd /w/cpupack && rm -rf out packed && mkdir out
    echo "--- intake (an empty Hub cache)"
    HF_HOME=/w/cpupack/emptyhf $E intake "$MODEL" --revision "$REV" | tee out/intake.txt | tail -25; echo "intake exit ${PIPESTATUS[0]}"
    echo "--- pack ($LAYOUT) from the pinned download"
    case "$LAYOUT" in penguin) L=mma ;; kestrel) L=i6 ;; linnet) L=i5 ;; wren) L=i4 ;; *) L=$LAYOUT ;; esac
    HF_HOME=/w/hf $E pack "$MODEL" packed --layout "$L" --threads "$(nproc)" 2>&1 | tee out/pack.txt | grep -E "exit|error|packed|Pack|layout|tensors" | head; echo "pack exit ${PIPESTATUS[0]}"
    echo "--- verify (cpu)"
    $G verify packed --device cpu 2>&1 | tee out/verify.txt | grep -E "OK|ok|error|FAIL|verif|tensors" | head; echo "verify exit ${PIPESTATUS[0]}"
    ls -la packed | head; du -sb packed
    cat packed/glyd.json | head -c 600; echo
    rm -rf packed; chown -R 1000:1000 /w/cpupack /w/home 2>/dev/null; true
  '
  echo "== end $(date -u +%FT%TZ)"
} > $W/out/cpupack-$LAYOUT.log 2>&1
