#!/bin/bash
# The release's BF16 GGUF file written again with every tensor in F32 (each bf16 value widened: the same numbers), by llama.cpp's own llama-quantize from the
# CI cache's build, on the CPU. usage: f32.sh
set -uo pipefail
W=${W:?the work directory on the machine}
{
  echo "== llama-quantize LFM3-1.7B-BF16.gguf LFM3-1.7B-F32.gguf F32 $(date -u +%FT%TZ)"
  docker run --rm --name lfm3dist-quant --gpus all -e CUDA_VISIBLE_DEVICES= --memory=24g -v glyd-ci-cache:/cache:ro -v $W:/w -e LD_LIBRARY_PATH=/cache/llama.cpp-build/llama.cpp/build/bin \
    nvidia/cuda:13.0.3-devel-ubuntu24.04 bash -c '/cache/llama.cpp-build/llama.cpp/build/bin/llama-quantize /w/gguf/LFM3-1.7B-BF16.gguf /w/gguf/LFM3-1.7B-F32.gguf F32 16 2>&1 | grep -v "^\[" | tail -12; echo "exit ${PIPESTATUS[0]}"; ls -l /w/gguf | sed "s/^[^ ]* [^ ]* [^ ]* [^ ]* //"; chown -R 1000:1000 /w/gguf' 2>&1 | grep -v 'NVIDIA\|license\|Container image\|^$\|=====\|CUDA'
  echo "== end $(date -u +%FT%TZ)"
} >> $W/out/pull.log 2>&1
