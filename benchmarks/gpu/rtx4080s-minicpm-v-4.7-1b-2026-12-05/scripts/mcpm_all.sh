#!/bin/bash
export W=$HOME/glyd-scratch/mcpmrec-w
S=$W/src/glyd-engine/src/runtime/reference/linear.rs
export CHATEXTRA="{\"chat_template_kwargs\":{\"enable_thinking\":false}}"
REPO=openbmb/MiniCPM-V-4.7-1B
SNAP=/w/$(cd $W && ls -d hub/models--openbmb--MiniCPM-V-4.7-1B/snapshots/*)
jq -c "select(.kind == \"completion\")" $W/prompts.jsonl > $W/prompts-c.jsonl
bash $W/fit.sh $REPO $REPO:kestrel $REPO:linnet $REPO:wren > $W/out/fit-mcpm.txt 2>&1
for lv in penguin kestrel linnet wren; do
  AFTER_READY="{ nvidia-smi --query-gpu=memory.used --format=csv,noheader; bash $W/time.sh http://127.0.0.1:8392 \$(curl -s http://127.0.0.1:8392/v1/models | jq -r .data[0].id) $W/prompts-c.jsonl 128 3; } > $W/out/time-mcpm-$lv.txt 2>&1" bash $W/session.sh mcpm-t-$lv glyd $REPO:$lv --users 1 --ctx 8192 --no-draft
done
bash $W/session.sh mcpm-vllm vllm $SNAP --dtype bfloat16 --gpu-memory-utilization 0.9 --max-model-len 8192 --max-logprobs 20
bash $W/dev.sh kcdn-final-random800 kindcheck minicpm --dir $SNAP --scratch /w/kc --ctx 1024 --chunk 800 --prompt 800 --steps 4
bash $W/dev.sh kindcheck-whole-final kindcheck --scratch /w/kc
bash $W/dev.sh logitscheck-whole-final logitscheck --fixtures /w/src/glyd-engine/tests/logits
sha256sum $W/target/release/glyd-engine > $W/out/final-binary.sha256
cp $S $W/linear_final.rs && cp $W/linear_diag.rs $S && touch $S
bash $W/build.sh; cp $W/build.log $W/build-diag.log
if grep -q BUILD-RC=0 $W/build.log; then
  ROWS=1 bash $W/kcdn.sh kcdnrows 0 31
  bash $W/kcdn.sh kcdn 1 3 59
fi
cp $W/linear_final.rs $S && touch $S
bash $W/build.sh; cp $W/build.log $W/build-final2.log
sha256sum $W/target/release/glyd-engine >> $W/out/final-binary.sha256
echo done > $W/out/chain8.done
