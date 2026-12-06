#!/bin/bash
# llama.cpp (the CI cache's build) on a GGUF file on the CPU, asked for the log-probabilities of the next token after every prefix of a run's sequences
# (llama_rows.py). No device is given to it (CUDA_VISIBLE_DEVICES empty: its CUDA library loads and finds none), so every product runs in ggml's CPU code.
# usage: llama.sh GGUF NAME SEQS T [PORT] [MORE ARGUMENTS OF THE SERVER]
set -uo pipefail
W=${W:?the work directory on the machine}; GGUF=$1; NAME=$2; SEQS=$3; T=$4; PORT=${5:-18431}; X=${6:-}
mkdir -p $W/out/$NAME
docker run -d --rm --name lfm3dist-llama-$NAME --gpus all -e CUDA_VISIBLE_DEVICES= --memory=24g -p 127.0.0.1:$PORT:8080 -v glyd-ci-cache:/cache:ro -v $W:/w \
  -e LD_LIBRARY_PATH=/cache/llama.cpp-build/llama.cpp/build/bin nvidia/cuda:13.0.3-devel-ubuntu24.04 \
  /cache/llama.cpp-build/llama.cpp/build/bin/llama-server -m /w/gguf/$GGUF -ngl 0 -c 4096 -np 1 -t 12 --host 0.0.0.0 --port 8080 $X > /dev/null
for _ in $(seq 1 90); do curl -sf -m 2 http://127.0.0.1:$PORT/health > /dev/null && break; sleep 2; done
{
  echo "\$ llama-server -m $GGUF -ngl 0 -c 4096 -np 1 -t 12 $X   (no device)"
  docker logs lfm3dist-llama-$NAME 2>&1 | grep -i 'system_info\|offloaded\|no usable GPU\|devices' | cut -c1-400 | head -6
  python3 -I $W/scripts/llama_rows.py http://127.0.0.1:$PORT $W/$SEQS $T $W/out/$NAME ${K:-4096}
} > $W/out/$NAME.txt 2>&1
docker stop lfm3dist-llama-$NAME > /dev/null
echo "$NAME done $(date -u +%T)" >> $W/out/steps.log
