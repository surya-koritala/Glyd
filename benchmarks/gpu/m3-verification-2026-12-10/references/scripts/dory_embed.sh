#!/bin/bash
# The L2 norms of Dory's embedding rows, in float32 from the release's bf16 (no GPU): whether feeding the raw row (vLLM) or its norm (transformers,
# Glyd) to the first attention can differ. The machine's existing Python environment, read only, in the GPU job's image.
set -uo pipefail
W=$(cd "$(dirname "$0")" && pwd); cd $W
SNAP=/w/$(ls -d hub/models--nvidia--NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/snapshots/*)
docker run --rm --name refs-emb --memory=16g -v $HOME:$HOME:ro -v $W:/w nvidia/cuda:13.0.3-devel-ubuntu24.04 $HOME/glyd-env/bin/python -I -c '
import sys, json, torch
from safetensors import safe_open
f = safe_open(sys.argv[1] + "/model.safetensors", "pt")
names = [n for n in f.keys() if "embed" in n]
print("tensors:", names)
e = f.get_tensor(names[0]).float()
n = e.norm(dim=1)
q = torch.quantile(n, torch.tensor([0.0, 0.01, 0.5, 0.99, 1.0]))
print("rows", e.shape[0], "width", e.shape[1], "L2 norm min/1%/median/99%/max", [round(x, 4) for x in q.tolist()])
ids = sorted({i for l in open("/w/prompts-dory-ids.jsonl") for i in json.loads(l)["prompt"]})
m = n[ids]
print("the prompts tokens:", len(ids), "distinct; L2 norm min/median/max", round(m.min().item(), 4), round(m.median().item(), 4), round(m.max().item(), 4))
' $SNAP 2>&1 | grep -v "^$\|==\|CUDA\|NVIDIA\|license\|container\|Copyright\|docs.nvidia\|tr: "
