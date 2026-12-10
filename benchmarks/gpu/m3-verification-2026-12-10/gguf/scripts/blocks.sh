#!/bin/bash
# Blocks of the types no earlier file held, cut from Granite 4.2 3B's files with llama.cpp's own values: each file rewritten in F32 (f32.sh, on the CPU), the
# blocks cut (cut_blocks.py: the first and the last tensor of the type, one block of a 256-value type, four of a 32-value
# type), the F32 rewrite deleted. Output: $W/out/blocks.jsonl, the lines added to glyd-engine/tests/fixtures/gguf/quantized-blocks.jsonl.
# usage: blocks.sh   env: W, LIMG
set -uo pipefail
W=${W:?the work directory on the machine}
export W LIMG
: > $W/out/blocks.jsonl
for spec in Q2_K:Q2_K Q3_K_M:Q3_K Q4_1:Q4_1 Q5_0:Q5_0 Q5_1:Q5_1; do
  q=${spec%%:*}; ty=${spec##*:}; n=granite-4.2-3b-$q
  [ -s $W/f32/$n-F32.gguf ] || bash $W/f32.sh $n
  python3 -I $W/cut_blocks.py $W/gguf/$n.gguf $W/f32/$n-F32.gguf $ty 1 >> $W/out/blocks.jsonl
  rm -f $W/f32/$n-F32.gguf
done
echo done > $W/out/blocks.done
