#!/bin/bash
# llama.cpp on its own F32 rewrite of each quantized file (f32.sh): the same weights as the quantized file decodes to, computed in floats (llama.cpp
# computes a quantized tensor's products on 8-bit activations; an F32 tensor's in floats). usage: f32_llama.sh QUANT...   (the runs are llama-f32-QUANT)
set -uo pipefail
W=${W:?the work directory on the machine}
export CHATEXTRA='{"chat_template_kwargs":{"enable_thinking":false}}'
for q in "$@"; do
  EXTRA='{"repeat_penalty":1.0,"presence_penalty":0,"frequency_penalty":0}' bash $W/session.sh llama-f32-$q llama /w/f32/$q-F32.gguf -ngl 99 -c 8192 -np 1 --jinja --repeat-penalty 1.0
done
echo done > $W/out/f32-llama.done
