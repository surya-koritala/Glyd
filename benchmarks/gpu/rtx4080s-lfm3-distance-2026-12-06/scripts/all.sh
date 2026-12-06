#!/bin/bash
# The record's runs in order. W: the work directory on the machine (src/ the tree with scripts/measure.patch applied, scripts/ these files, out/ the runs'
# files, gguf/ the GGUF files); GPU_LOCK: the lock file the users of the GPU share. Only eng.sh and kind.sh use the GPU (a few seconds each); each was
# started only when the repository showed no GPU workflow in progress, except the last three (the README says what happened).
set -uo pipefail
cd ${W:?the work directory on the machine}; : ${GPU_LOCK:?the lock file that the users of the GPU share}
A="--users 15 --tokens 16 --prompt-tokens 64"; S=GLYD_REF_SEQS=/w/out/text.txt; AR="--users 16 --tokens 8 --prompt-tokens 100"
mkdir -p out gguf
scripts/build.sh main
curl -sSfL --retry 3 -o gguf/LFM3-1.7B-BF16.gguf https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF/resolve/main/LFM3-1.7B-BF16.gguf
scripts/f32.sh
scripts/pull.sh LiquidAI/LFM3-1.7B
# out/text.txt: the text's 15 sequences (seqs-text.txt); seq11.txt and seq1.txt its lines 12 and 2; trace4.txt its lines 12, 13, 2 and 15
sed -n 12p out/text.txt > out/seq11.txt; sed -n 2p out/text.txt > out/seq1.txt; for l in 12 13 2 15; do sed -n ${l}p out/text.txt; done > out/trace4.txt
# llama.cpp on the CPU, the F32 file (twice: the second with an f32 key-value cache) and the BF16 file
scripts/llama.sh LFM3-1.7B-F32.gguf ll-f32-text out/text.txt 16
scripts/llama.sh LFM3-1.7B-BF16.gguf ll-bf16-text out/text.txt 16
scripts/llama.sh LFM3-1.7B-F32.gguf ll-f32kv-text out/text.txt 16 18432 "-ctk f32 -ctv f32"
# the CPU reference: f32, as described, with the engine's points, with every point of a bf16 reader; then the points moved one at a time
scripts/refvar.sh t-f32 "$A" $S GLYD_REF_F32=all
scripts/refvar.sh t-desc "$A" $S
scripts/refvar.sh t-eng "$A" $S GLYD_REF_ROUND=res,pre,post,prod,cy,m,final,head
scripts/refvar.sh t-torch "$A" $S GLYD_REF_ROUND=res,pretwice,posttwice,prod,cu,cconv,cy,act,m,finaltwice,head
scripts/variants.sh & scripts/variants2.sh & scripts/variants3.sh &
# the engine, held to the reference's recorded rows, its own rows written: the 15 prompts at once (twice), a prompt a pass, four at once
scripts/eng.sh e-text t-desc.rec "$A" $S
scripts/eng.sh e-text-bp0 t-desc.rec "$A" $S GLYD_ENGINE_BATCH_PREFILL=0
scripts/eng.sh e-text-2 t-desc.rec "$A" $S
scripts/kind.sh k-seq11 out/seq11.txt 16
wait
scripts/eng.sh e-trace4 x-f32.rec "--users 4 --tokens 16 --prompt-tokens 64" GLYD_REF_SEQS=/w/out/trace4.txt
scripts/kind.sh k-seq1 out/seq1.txt 16
scripts/llama.sh LFM3-1.7B-F32.gguf ll-f32-rule out/rule.txt 8
scripts/llama.sh LFM3-1.7B-BF16.gguf ll-bf16-rule out/rule.txt 8
# sequence 11 alone, the text in the reverse order, the rule's sequences
scripts/eng.sh e-seq11 q-seq11.rec "--users 1 --tokens 16 --prompt-tokens 64" GLYD_REF_SEQS=/w/out/seq11.txt
scripts/eng.sh e-rev t-rev.rec "$A" GLYD_REF_SEQS=/w/out/text-rev.txt
scripts/eng.sh e-rule r-desc2.rec "$AR" GLYD_REF_SEQS=/w/out/rule.txt
scripts/tables.sh
