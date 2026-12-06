#!/bin/bash
# llama.cpp's own dequantization of a quantized file: llama-quantize of the CI cache's build rewrites the file with every tensor in F32. It computes on
# the CPU (no device is shown to it), but its libraries load the GPU's driver, so it runs under the machine's GPU lock as every GPU run does.
# usage: f32.sh QUANT...   ($W/gguf/LFM3-1.7B-QUANT.gguf to $W/f32/QUANT-F32.gguf)
set -uo pipefail
W=${W:?the work directory on the machine}
B=/cache/llama.cpp-build/llama.cpp/build/bin
mkdir -p $W/f32 $W/out
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  for q in "$@"; do
    docker run --rm --name ggufq-f32 --gpus all --memory=24g -v glyd-ci-cache:/cache:ro -v $W:/w -e LD_LIBRARY_PATH=$B -e CUDA_VISIBLE_DEVICES= nvidia/cuda:13.0.3-devel-ubuntu24.04 \
      bash -c "$B/llama-quantize --allow-requantize /w/gguf/LFM3-1.7B-$q.gguf /w/f32/$q-F32.gguf F32 2>&1 | tail -4; chown 1000:1000 /w/f32/$q-F32.gguf" > $W/out/f32-$q.log 2>&1
  done
) 9> $HOME/glyd-scratch/gpu.lock
echo done > $W/out/f32.done
