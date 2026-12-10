#!/bin/bash
# llama.cpp's own dequantization of a quantized file: llama-quantize of llama.cpp's official image rewrites the file with every tensor in F32. It runs on
# the CPU in a container given no GPU (the image loads its CUDA backend at run time and goes on without it), so it takes no turn on the card.
# usage: f32.sh NAME...   ($W/gguf/NAME.gguf to $W/f32/NAME-F32.gguf; the log in $W/out/f32-NAME.log)
set -uo pipefail
W=${W:?the work directory on the machine}
LIMG=${LIMG:-ghcr.io/ggml-org/llama.cpp:full-cuda}
mkdir -p $W/f32 $W/out
for n in "$@"; do
  t0=$(date +%s)
  docker run --rm --name g842-f32 --memory=16g --user $(id -u):$(id -g) -v $W:/w --entrypoint /app/llama-quantize $LIMG \
    --allow-requantize /w/gguf/$n.gguf /w/f32/$n-F32.gguf F32 > $W/out/f32-$n.full.log 2>&1
  { grep -i -E "build|cuda|backend|error|quant size|total time" $W/out/f32-$n.full.log | head -12
    echo "seconds: $(( $(date +%s) - t0 )); bytes: $(stat -c %s $W/f32/$n-F32.gguf 2> /dev/null)"; } > $W/out/f32-$n.log
done
