#!/bin/bash
# W: the work directory (the clone in $W/Glyd, the build in $W/target); LOCK: the machine's GPU lock file
# under the GPU lock: fit of the directory, then serve it twice (the first and second start), each with a chat reply and a tool call
cd $W
exec 9> $LOCK
flock 9
GPU=1 ./eng.sh fit /w/q4hb > fit-hb.txt 2>&1
./serve-check.sh 1 > serve-check-1.txt 2>&1
./serve-check.sh 2 > serve-check-2.txt 2>&1
echo phase2 done $(date -u +%H:%M:%S) >> serve-check-2.txt
