#!/bin/bash
# item 2: Qwen4's release at kestrel, two starts: the first packs its experts once into the cache and loads; the second reads them
cd $W
exec 9> $LOCK
flock 9
./start.sh k1 Qwen/Qwen4-35B-A3B:kestrel 1200 > item2-k1.txt 2>&1
./start.sh k2 Qwen/Qwen4-35B-A3B:kestrel 600 > item2-k2.txt 2>&1
du -sh home/.cache/glyd/engine/* >> item2-k2.txt 2>&1
echo "item2 done $(date -u +%H:%M:%S)" >> item2-k2.txt
