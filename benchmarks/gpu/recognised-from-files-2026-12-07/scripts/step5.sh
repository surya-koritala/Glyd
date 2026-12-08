#!/bin/bash
# vLLM 0.30.0 on the same token ids (its own Qwen3MoeForCausalLM, no trust_remote_code), then the comparison.
set -u
W=${WORK:?the working folder}
export HF_HOME=$W/hf VLLM_USE_FLASHINFER_SAMPLER=0 HOME=$W/home HF_HUB_OFFLINE=1
dir=$(ls -d $W/hf/hub/models--alea-institute--alea-r4-3B-A0.7B-Base/snapshots/*/ | head -1)
echo "model dir: $dir"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
$VLLM_ENV/bin/python $W/vllm_side.py "$dir" $W/out/glyd.json $W/out/vllm.json 32 > $W/out/vllm_side.txt 2>&1; echo VLLM-RC=$?
tail -3 $W/out/vllm_side.txt
python3 $W/compare.py $W/out/glyd.json $W/out/vllm.json > $W/out/compare.json; echo CMP-RC=$?
cat $W/out/compare.json
