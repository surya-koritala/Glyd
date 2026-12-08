#!/bin/bash
# Downloads the release into this directory's own Hub cache (deleted when the work is done).
set -uo pipefail
W=${W:?the work directory on the machine}
export HF_HUB_CACHE=$W/hf HOME=$W/home
mkdir -p $HF_HUB_CACHE $HOME
cd $W && ./target/release/glyd pull "${1:-Qwen/Qwen4-35B-A3B}" > $W/pull.log 2>&1
echo "PULL-RC=$? $(date)" >> $W/pull.log
du -sh $HF_HUB_CACHE >> $W/pull.log
