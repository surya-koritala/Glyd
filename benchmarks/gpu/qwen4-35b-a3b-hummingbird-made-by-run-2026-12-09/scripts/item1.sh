#!/bin/bash
# item 1: fit of the release at hummingbird, then two starts of serve at hummingbird: the first makes the directory (the corpus pass, the pack), the second loads it
cd $W
exec 9> $LOCK
flock 9
GPU=1 ./eng.sh fit Qwen/Qwen4-35B-A3B:hummingbird > item1-fit.txt 2>&1
./start.sh h1 Qwen/Qwen4-35B-A3B:hummingbird 3600 > item1-h1.txt 2>&1
./start.sh h2 Qwen/Qwen4-35B-A3B:hummingbird 600 > item1-h2.txt 2>&1
GPU=1 ./eng.sh fit Qwen/Qwen4-35B-A3B:hummingbird > item1-fit-after.txt 2>&1
du -sh home/.cache/glyd/engine/* >> item1-h2.txt 2>&1
echo "item1 done $(date -u +%H:%M:%S)" >> item1-h2.txt
