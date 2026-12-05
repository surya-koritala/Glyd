#!/bin/bash
# The sessions of this record. usage: all.sh STEP...   (each step is a function below; the steps of a model in order: X_prep, X_glyd, X_ref)
# A configuration of an engine is three measured sessions (1, 4 and 16 users; each a new server) and, for Glyd and llama.cpp, three more starts
# of the 1-user server for the load time (vLLM's three measured sessions are the same server and give its three).
set -uo pipefail
W=${W:?the work directory on the machine}
S="bash $W/scripts/session.sh"
snap() { ls -d $W/hub/models--$(echo $1 | sed 's|/|--|')/snapshots/* | head -1 | sed "s|^$W|/w|"; }
prep() {  # REPO NAME: the release, its prompts, the plan
  bash $W/scripts/pull.sh release $1
  $HOME/glyd-env/bin/python $W/scripts/mkprompts.py $(snap $1 | sed "s|^/w|$W|")/tokenizer.json $W/src $W/prompts/$2.json > $W/out/prompts-$2.txt 2>&1
  docker run --rm --name speedtab-fit --gpus all --memory=8g -v $W:/w -e HOME=/w/home -e HF_HUB_CACHE=/w/hub -e HF_HUB_OFFLINE=1 nvidia/cuda:13.0.3-devel-ubuntu24.04 \
    bash -c 'for m in "$@"; do echo "\$ glyd-engine fit $m"; /w/target/release/glyd-engine fit $m 2>&1; echo "exit $?"; done' -- "$1 --ctx 8192 --users 1" "$1:kestrel --ctx 8192 --users 1" "$1 --ctx 8192 --users 16" "$1:kestrel --ctx 8192 --users 16" 2>&1 | sed -n '/^\$ glyd-engine/,$p' > $W/out/fit-$2.txt
}
glyd() {  # TAG MODEL[:LEVEL] NAME
  for n in 1 4 16; do $S $1-u$n glyd $2 $n bench $W/prompts/$3.json --users $n --ctx 8192 --no-draft; done
  for i in 1 2 3; do $S $1-load$i glyd $2 1 load $W/prompts/$3.json --users 1 --ctx 8192 --no-draft; done
}
llama() {  # TAG FILE NAME
  for n in 1 4 16; do $S $1-u$n llama /w/gguf/$2 $n bench $W/prompts/$3.json -ngl 99 -c $((8192 * n)) -np $n --repeat-penalty 1.0; done
  for i in 1 2 3; do $S $1-load$i llama /w/gguf/$2 1 load $W/prompts/$3.json -ngl 99 -c 8192 -np 1 --repeat-penalty 1.0; done
}
vllm() {  # TAG REPO NAME
  for n in 1 4 16; do $S $1-u$n vllm $(snap $2) $n bench $W/prompts/$3.json --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192; done
}
G=ibm-granite/granite-4.2-3b; L=LiquidAI/LFM3-1.7B; SW=ibm-granite/granite-swash-3b-a600m; M=JetBrains/Mellum2.1-12B-A2.5B-Instruct
granite_prep() { prep $G granite; }
granite_glyd() { glyd granite-glyd-penguin $G:penguin granite; glyd granite-glyd-kestrel $G:kestrel granite; }
granite_ref() { vllm granite-vllm-bf16 $G granite; llama granite-llama-bf16 granite-4.2-3b-bf16.gguf granite; llama granite-llama-q6k granite-4.2-3b-Q6_K.gguf granite; }
lfm_prep() { prep $L lfm; }
lfm_glyd() { glyd lfm-glyd-penguin $L:penguin lfm; glyd lfm-glyd-kestrel $L:kestrel lfm; }
lfm_ref() { $S lfm-vllm-bf16-u1 vllm $(snap $L) 1 bench $W/prompts/lfm.json --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192; llama lfm-llama-bf16 LFM3-1.7B-BF16.gguf lfm; llama lfm-llama-q6k LFM3-1.7B-Q6_K.gguf lfm; }
swash_prep() { prep $SW swash; }
swash_glyd() { glyd swash-glyd-penguin $SW:penguin swash; glyd swash-glyd-kestrel $SW:kestrel swash; }
swash_ref() { vllm swash-vllm-bf16 $SW swash; llama swash-llama-bf16 granite-swash-3b-a600m-BF16.gguf swash; }
mellum_prep() { prep $M mellum; }
mellum_glyd() { $S mellum-glyd-penguin-u1 glyd $M:penguin 1 bench $W/prompts/mellum.json --users 1 --ctx 8192 --no-draft; glyd mellum-glyd-kestrel $M:kestrel mellum; }
mellum_ref() { $S mellum-vllm-bf16-u1 vllm $(snap $M) 1 bench $W/prompts/mellum.json --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192; llama mellum-llama-q6k Mellum2.1-12B-A2.5B-Instruct-Q6_K.gguf mellum; }
for step in "$@"; do echo "$step begins $(date -u +%FT%TZ)" >> $W/out/steps.log; $step; echo "$step ends $(date -u +%FT%TZ)" >> $W/out/steps.log; done
