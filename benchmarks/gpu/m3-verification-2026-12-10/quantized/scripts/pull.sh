#!/bin/bash
# The releases of this part from the Hub, without a token (all public), into the work directory's own Hub cache, with huggingface_hub's CLI
# of vLLM's image: the files both engines read, no repository's Python files, no GGUF, no images or evaluation folders. Prints each repo's
# revision and bytes, and the disk before and after.
# usage: pull.sh REPO...
set -uo pipefail
W=${W:?the work directory}
df -h $W | tail -1
for r in "$@"; do
  case $r in
    nvidia/Cosmos3-Edge) inc=(--include "*.json" --include "*.jinja" --include "transformer/*" --include "vision_encoder/*" --include "text_tokenizer/*" --exclude "assets/*") ;;
    *) inc=(--exclude "*.py" --exclude "*.gguf" --exclude "eval/*" --exclude "recipe/*" --exclude "wheel/*" --exclude "assets/*" --exclude "*.pdf" --exclude "*.png" --exclude "*.jpg" --exclude "*.jpeg" --exclude "*.svg") ;;
  esac
  t0=$(date +%s)
  docker run --rm --network host -u $(id -u):$(id -g) -v $W:$W -e HOME=$W/refhome -e HF_HUB_CACHE=$W/hub -e HF_HUB_DISABLE_TELEMETRY=1 --entrypoint hf \
    vllm/vllm-openai:v0.35.0 download "$r" "${inc[@]}" > $W/out/pull-$(basename $r).log 2>&1
  rc=$?
  d=$W/hub/models--${r/\//--}
  echo "$r rc=$rc revision $(cat $d/refs/main 2>/dev/null) $(du -sbL $d/snapshots 2>/dev/null | cut -f1) bytes in $(( $(date +%s) - t0 )) s"
done
df -h $W | tail -1
