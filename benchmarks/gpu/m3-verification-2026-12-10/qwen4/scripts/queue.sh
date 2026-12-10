#!/bin/bash
# The record's Qwen4 runs in the order they were made: takes of the GPU lock, each waiting for the card to be free of CI's GPU job.
# `queue.sh` all five; `queue.sh 4` the fourth and fifth; `queue.sh 5` the fifth alone. (users4,linnet in the third was refused at its start, the computer's memory short: CI's runners
# held 34 GiB then; it ran at wren in the fourth)
W=${W:?the work directory on the machine}
cd $W
if [ "${1:-all}" = all ]; then
  bash scripts/run.sh images rm > out/g1.txt 2>&1
  bash scripts/run.sh saved,linnet ask,linnet > out/g2.txt 2>&1
  bash scripts/run.sh users4,linnet rm saved,wren > out/g3.txt 2>&1
fi
[ "${1:-all}" = 5 ] || bash scripts/run.sh users4,wren mode,lock-64k,lock,65536 mode,mmap,mmap,default mode,lock-4g,lock,4294967296 rm > out/g4.txt 2>&1
echo "queue done $(date -u +%FT%TZ)" >> out/g4.txt
# (the fifth, added after the fourth: why the four at once part from alone)
bash scripts/run.sh exact,wren users4b,wren rm > out/g5.txt 2>&1
