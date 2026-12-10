#!/bin/bash
# A release written as GGUF by llama.cpp's own converter, from its official image (no GPU). The converter reads the config with
# trust_remote_code=False and falls back to config.json (Domyn Edge's model type is not in its transformers); Nanbeige's tokenizer is read by
# sentencepiece from tokenizer.model. No Python file of a repository was fetched (pull.sh), so none could be run.
# usage: convert.sh NAME REPO OUTTYPE      (OUTTYPE bf16 or f32; the file gguf/NAME-OUTTYPE.gguf)
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
N=$1; R=$2; T=$3; SNAP=/w/$(ls -d hub/models--$(echo $R | sed 's|/|--|')/snapshots/*)
mkdir -p gguf
{
  echo "== convert $R $T $(date -u +%FT%TZ); disk: $(df -h --output=avail / | tail -1)"
  docker run --rm --name refs-conv-$N-$T --memory=28g --memory-swap=28g --user 1000:1000 -v $W:/w -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
    --entrypoint python3 ${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda} /app/convert_hf_to_gguf.py $SNAP --outtype $T \
    --outfile /w/gguf/$N-$T.gguf 2>&1 | grep -v "^INFO:hf-to-gguf:\(gguf: \|blk\|token_embd\|output\)" | tail -25
  echo "rc=${PIPESTATUS[0]}"
  ls -l gguf/$N-$T.gguf
  echo "== end $(date -u +%FT%TZ); disk: $(df -h --output=avail / | tail -1)"
} >> $W/out/convert.log 2>&1
