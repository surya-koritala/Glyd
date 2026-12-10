#!/bin/bash
# The releases fetched into the work directory's own Hub cache (not CI's), public, no token, by huggingface_hub of the machine's existing Python
# environment (read only, in the GPU job's image). No Python file of a repository is fetched (allow-list below), so none can be run.
# usage: pull.sh REPO REVISION...
set -uo pipefail
W=${W:?the work directory on the machine}
for spec in "$@"; do
  repo=${spec%@*}; rev=${spec#*@}
  {
    echo "== pull $repo@$rev $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
    t0=$(date +%s)
    docker run --rm --name refs-pull --memory=8g --network host -v $HOME:$HOME:ro -v $W:/w -e HOME=/tmp -e HF_HUB_CACHE=/w/hub \
      -e HF_HUB_DISABLE_TELEMETRY=1 -e HF_HUB_ENABLE_HF_TRANSFER=0 --user 1000:1000 nvidia/cuda:13.0.3-devel-ubuntu24.04 \
      $HOME/glyd-env/bin/python -I -c '
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], revision=sys.argv[2], token=False,
    allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer.model", "*.txt"])
print(p)' "$repo" "$rev" 2>&1 | grep -v -i 'warn\|progress' | tail -3
    echo "seconds: $(( $(date +%s) - t0 ))"
    d=$W/hub/models--$(echo $repo | sed 's|/|--|')
    # a download by revision writes no refs/main, by which Glyd finds a release in the cache
    mkdir -p $d/refs && printf %s "$rev" > $d/refs/main
    echo "bytes: $(du -sbL $d/snapshots | cut -f1)"; ls -l $d/snapshots/*/ | awk 'NR>1 {print $5, $9}'
    echo "== end $(date -u +%FT%TZ); disk: $(df -h --output=avail,pcent / | tail -1)"
  } >> $W/out/pull.log 2>&1
done
echo done >> $W/out/pull.log
