#!/bin/bash
# #569 on one GPU: granite4.2:3b served with the host tier of KV pages on (8 GiB) and off (0), the pools held to 200 blocks (GLYD_ENGINE_PAGES, a development
# build's) so that a second conversation takes most of the first one's blocks; the first comes back for its next turn (kvresume.py) and the replies are compared.
# Then keepcheck --kv-host on the release's own directory. In a container of the GPU job's image, the engine built as the GPU job builds it; the GPU lock taken.
# usage: run.sh   (W: a directory with kvresume.py, out/ and hf/, the Hub cache the model is pulled into; E: the engine inside the container)
set -uo pipefail
W=${W:-$PWD}
E=${E:-/cache/target-sm89/release/glyd-engine}
IMG=nvidia/cuda:13.0.3-devel-ubuntu24.04
mkdir -p "$W/hf" "$W/out"
(
  flock -w 1800 9 || { echo "no lock in 30 minutes"; exit 1; }
  echo "== $(date -u +%FT%TZ) $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
  docker run --rm --gpus all --network host -v glyd-ci-cache:/cache:ro -v "$W:/w" -e HF_HOME=/w/hf -e HOME=/w/home -e E="$E" $IMG bash -c '
    apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 curl ca-certificates > /dev/null
    $E pull granite4.2:3b 2>&1 | tail -n 1
    for tier in 8 0; do
      GLYD_ENGINE_PAGES=200 $E serve granite4.2:3b --port 18569 --users 1 --ctx 4096 --kv-host-memory $tier --no-think > /w/out/serve-$tier.log 2>&1 &
      for i in $(seq 600); do curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:18569/v1/models | grep -q 200 && break; sleep 0.5; done
      python3 /w/kvresume.py http://127.0.0.1:18569 granite4.2:3b /w/out/kv-$tier.json > /dev/null
      kill %1; wait
    done
    python3 - <<PY
import json
on, off = (json.load(open(f"/w/out/kv-{t}.json")) for t in (8, 0))
for k in ("turn1", "other", "turn2"):
    print(k, "same reply" if on[k]["reply"] == off[k]["reply"] else "DIFFERENT reply", "| prompt", on[k]["usage"]["prompt_tokens"], "| ttft on", on[k]["ttft_s"], "off", off[k]["ttft_s"], "|", repr(on[k]["reply"][:70]))
print("kv_host after, tier on:", on["kv_host_after"])
PY
    snap=$(ls -d /w/hf/hub/models--ibm-granite--granite-4.2-3b/snapshots/*/ | head -n 1)
    GLYD_ENGINE_PAGES=24 $E keepcheck dense --kv-host --dir "$snap" --ctx 1024'
  echo "== end $(date -u +%FT%TZ)"
) 9> "$HOME/glyd-scratch/gpu.lock"
