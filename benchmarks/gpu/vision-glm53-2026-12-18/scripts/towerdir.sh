#!/bin/bash
# The release's tower alone in a directory: its config, processor settings, chat template and tokenizer, and the one shard that holds the tower's
# tensors (model.visual., with four of the text model's), indexed alone. The text model's other 61 shards are not fetched.
# usage: towerdir.sh REPO REVISION SHARD DIR
set -euo pipefail
R=$1; V=$2; S=$3; D=$4
mkdir -p "$D"
for f in config.json generation_config.json processor_config.json tokenizer.json tokenizer_config.json chat_template.jinja "$S"; do
  curl -sfL --retry 3 -o "$D/$f" "https://huggingface.co/$R/resolve/$V/$f"
done
python3 - "$D" "$S" <<'PY'
import json, struct, sys
d, s = sys.argv[1], sys.argv[2]
with open(f"{d}/{s}", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    h = json.loads(f.read(n))
h.pop("__metadata__", None)
json.dump({"metadata": {}, "weight_map": {k: s for k in h}}, open(f"{d}/model.safetensors.index.json", "w"))
print(f"{len(h)} tensors in {s}, {sum(1 for k in h if k.startswith('model.visual.'))} of the tower")
PY
