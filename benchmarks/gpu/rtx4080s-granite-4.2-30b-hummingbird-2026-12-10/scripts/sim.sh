#!/bin/bash
# a smaller card on this one: hold all but FREE GiB of the GPU, then run the release with no level named (the planner takes what loads), one answer. $1 = FREE GiB, $2 = log
cd $WORK
export HF_HOME=$WORK/hf GLYD_CACHE=$WORK/cache
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
hold=$(echo "scale=2; $free/1024 - $1" | bc)
./bin/glyd-engine gpuhold $hold > $2.hold 2>&1 &
h=$!; sleep 8
nvidia-smi --query-gpu=memory.used,memory.free --format=csv >> $2
t0=$(date +%s)
./bin/glyd-engine fit ibm-granite/granite-4.2-30b >> $2 2>&1
./bin/glyd-engine run ibm-granite/granite-4.2-30b --yes --max-tokens 24 --prompt "What is the capital of France? Answer in one word." >> $2 2>&1
echo "run took $(( $(date +%s) - t0 )) s" >> $2
kill $h
