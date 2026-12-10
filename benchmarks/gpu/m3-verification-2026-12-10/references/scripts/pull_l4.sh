#!/bin/bash
# pull.sh for the L4 machine, which has no Python of its own: huggingface_hub of vLLM's official image. Public, no token, no Python file fetched.
# usage: pull_l4.sh REPO@REVISION...
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
for spec in "$@"; do
  repo=${spec%@*}; rev=${spec#*@}
  {
    echo "== pull $repo@$rev $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent /data | tail -1)"
    docker run --rm --name refs-pull --network host --user $(id -u):$(id -g) -v $W:/w -e HOME=/tmp -e HF_HUB_CACHE=/w/hub -e HF_HUB_DISABLE_TELEMETRY=1 \
      --entrypoint python3 ${VLLM_IMAGE:-vllm/vllm-openai:v0.35.0} -I -c '
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], token=False, allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer.model", "*.txt"]))' "$repo" "$rev" 2>&1 | tail -1
    d=hub/models--$(echo $repo | sed 's|/|--|'); mkdir -p $d/refs && printf %s "$rev" > $d/refs/main
    echo "bytes: $(du -sbL $d/snapshots | cut -f1)"
    echo "== end $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent /data | tail -1)"
  } >> out/pull-l4.log 2>&1
done
