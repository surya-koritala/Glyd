#!/bin/bash
# The quantized files of one release, each read by Glyd (decoded, held as bf16, at the penguin level) and by llama.cpp, and llama.cpp on its own F32
# rewrite of the file: a server of each asked the same prompts greedily with the repetition penalty off, every chat with the template's thinking off.
# The F32 rewrite runs on the CPU (f32.sh); the three servers of a file take one turn of the machine's GPU queue (gpu-run), one after another
# (file.sh). W is given to that turn by name: gpu-run sets a W of its own.
# usage: all.sh PREFIX QUANT...   (PREFIX-QUANT.gguf in $W/gguf; the runs are glyd-, llama- and llama-f32-PREFIX-QUANT)
# env: W, E (the engine), QN (the name the queue logs), LIMG (llama.cpp's image)
set -uo pipefail
W=${W:?the work directory on the machine}; QN=${QN:?the name the GPU queue logs}; GR=${GR:-$HOME/bin/gpu-run}
export W E LIMG
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
P=$1; shift
for q in "$@"; do
  n=$P-$q
  [ -s $W/f32/$n-F32.gguf ] || bash $W/f32.sh $n
  $GR $QN -- env W=$W bash $W/file.sh $n
done
echo "all-done $P $*" >> $W/out/all.done
