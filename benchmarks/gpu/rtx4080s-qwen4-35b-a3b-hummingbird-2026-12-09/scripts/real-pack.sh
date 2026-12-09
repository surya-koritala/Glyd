#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target); LOCK: the machine's GPU lock file
# the pack at the hummingbird level from the counts (CPU only), timed
cd $W
t0=$(date +%s)
./eng.sh pack Qwen/Qwen4-35B-A3B /w/q4hb --layout hummingbird --usage /w/q4-usage.json --threads 24
echo "pack exit $? in $(( $(date +%s) - t0 )) s"
