#!/bin/bash
# The second pass, whose figures the record's table gives: every configuration that ran in the first pass (all.sh) again, each session waiting
# for the machine to be clean (session.sh, CLEAN=1), the first pass's files kept beside it (pass1/). Then what the first pass showed was needed:
# llama.cpp at 16 users with 4,096 tokens a user where 16 times 8,192 did not fit the card, and Glyd's own timing of its passes (PROF=1).
set -uo pipefail
W=${W:?the work directory on the machine}
source $W/scripts/all.sh
export CLEAN=1
step() { echo "again: $* begins $(date -u +%FT%TZ)" >> $W/out/steps.log; "$@"; echo "again: $* ends $(date -u +%FT%TZ)" >> $W/out/steps.log; }
step granite_glyd
step vllm granite-vllm-bf16 $G granite
step llama granite-llama-bf16 granite-4.2-3b-bf16.gguf granite
step llama granite-llama-q6k granite-4.2-3b-Q6_K.gguf granite
step $S granite-llama-bf16-ctx4096-u16 llama /w/gguf/granite-4.2-3b-bf16.gguf 16 bench $W/prompts/granite.json -ngl 99 -c 65536 -np 16 --repeat-penalty 1.0
step lfm_glyd
step llama lfm-llama-bf16 LFM3-1.7B-BF16.gguf lfm
step llama lfm-llama-q6k LFM3-1.7B-Q6_K.gguf lfm
step swash_glyd
step vllm swash-vllm-bf16 $SW swash
step glyd mellum-glyd-kestrel $M:kestrel mellum
step llama mellum-llama-q6k Mellum2.1-12B-A2.5B-Instruct-Q6_K.gguf mellum
[ -n "${MELLUM_LLAMA_U16_4096:-}" ] && step $S mellum-llama-q6k-ctx4096-u16 llama /w/gguf/Mellum2.1-12B-A2.5B-Instruct-Q6_K.gguf 16 bench $W/prompts/mellum.json -ngl 99 -c 65536 -np 16 --repeat-penalty 1.0
export PROF=1
for m in "granite $G" "lfm $L" "swash $SW"; do
  set -- $m
  for n in 1 16; do step $S $1-glyd-penguin-prof-u$n glyd $2:penguin $n bench $W/prompts/$1.json --users $n --ctx 8192 --no-draft; done
done
step $S mellum-glyd-kestrel-prof-u1 glyd $M:kestrel 1 bench $W/prompts/mellum.json --users 1 --ctx 8192 --no-draft
echo "again: all done $(date -u +%FT%TZ)" >> $W/out/steps.log
