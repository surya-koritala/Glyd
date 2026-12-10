#!/bin/bash
# tf_ask.py in a throwaway container of SGLang's image (its torch and transformers; bitsandbytes from PyPI, which the image lacks), under the
# machine's GPU queue. Fed the ids Glyd made of the NF4 release (out/cnf4-glyd.prompts-ids.jsonl).
#   cnf4-tf-bf16  the NF4 release as saved (bitsandbytes NF4, bf16 compute); twice (the second pass: -again)
#   c3-tf-bf16    the bf16 release (its root index names the transformer/ shards); c3-tf-f32 the same in float32
# usage: tf_run.sh TAG MODEL_DIR DTYPE [again]
set -uo pipefail
W=${W:?the work directory}; TAG=$1; M=$2; DT=$3; AG=${4:-}
SIMG=lmsysorg/sglang:v1.0.0-runtime
IDS=$W/out/cnf4-glyd.prompts-ids.jsonl
$HOME/bin/gpu-run quantized -- docker run --rm --name quantized-tf --gpus all --memory=26g --memory-swap=26g --network host -v $W:$W \
  -e HOME=$W/refhome -e HF_HOME=$W/refhome/hf -e HF_HUB_OFFLINE=1 -e DO_NOT_TRACK=1 --entrypoint bash $SIMG -c "
    pip install --no-cache-dir -q 'bitsandbytes>=0.46.1' && pip list 2> /dev/null | grep -i bitsandbytes
    nvidia-smi --query-gpu=memory.used --format=csv,noheader
    python3 -I $W/tf_ask.py $M $IDS $W/out/$TAG 5 64 $DT && { [ -z '$AG' ] || python3 -I $W/tf_ask.py $M $IDS $W/out/$TAG-again 5 64 $DT; }" \
  > $W/out/run-$TAG.log 2>&1
echo "rc=$?" >> $W/out/run-$TAG.log
tail -n 12 $W/out/run-$TAG.log
