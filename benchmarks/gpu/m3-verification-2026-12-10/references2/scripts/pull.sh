#!/bin/bash
# The releases of this part, from the Hub without a token (all public), into the work directory's own Hub cache, with huggingface_hub of vLLM's image:
# the files the two engines read (the Cosmos3 repos' text model and generator in transformer/, the vision encoder vLLM's reader loads, not the vae/ or
# assets/); no repository's Python files. Prints each repo's revision and bytes, and the disk before and after. (The run of the record gave the
# Cosmos3 repos' patterns to one --include, which the CLI took as file names: their root files came by a second `hf download REPO FILE...`.)
# usage: pull.sh REPO...
set -uo pipefail
W=${W:?the work directory}
df -h /data | tail -1
for r in "$@"; do
  case $r in
    nvidia/Cosmos3-Edge*) inc=(--include "*.json" --include "*.jinja" --include "transformer/*" --include "vision_encoder/*" --include "text_tokenizer/*" --exclude "assets/*") ;;
    *) inc=(--exclude "*.py" --exclude "wheel/*" --exclude "assets/*" --exclude "*.pdf" --exclude "*.png" --exclude "*.svg") ;;
  esac
  t0=$(date +%s)
  docker run --rm --network host -v /data/glyd-scratch:/data/glyd-scratch -e HF_HUB_CACHE=$W/hub -e HF_HUB_DISABLE_TELEMETRY=1 --entrypoint hf \
    vllm/vllm-openai:v0.35.0 download "$r" "${inc[@]}" > $W/out/pull-$(basename $r).log 2>&1
  rc=$?
  d=$W/hub/models--${r/\//--}
  echo "$r rc=$rc revision $(cat $d/refs/main 2>/dev/null) $(du -sbL $d/snapshots 2>/dev/null | cut -f1) bytes in $(( $(date +%s) - t0 )) s"
done
df -h /data | tail -1
