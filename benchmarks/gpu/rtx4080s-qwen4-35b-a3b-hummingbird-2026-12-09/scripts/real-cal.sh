#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target); LOCK: the machine's GPU lock file
# the corpus pass of the release at wren, every expert on the L4 (run under the lock), timed
cd $W
t0=$(date +%s)
GPU=1 ./eng.sh calibrate-experts Qwen/Qwen4-35B-A3B /w/q4-usage.json --level wren --context 4096
echo "calibrate exit $? in $(( $(date +%s) - t0 )) s"
