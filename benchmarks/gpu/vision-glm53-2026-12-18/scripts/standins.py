#!/usr/bin/env python3
"""Beside the tower's shard (towerdir.sh), a one-value stand-in for every other tensor of the release (by the release's own index), in one file
(standins.safetensors), and the index made anew over both: `towercheck` then reads the release's config as it is, and no check reads a stand-in.
usage: standins.py DIR RELEASE_INDEX SHARD"""
import json, struct, sys

d, idx, shard = sys.argv[1], sys.argv[2], sys.argv[3]
wm = json.load(open(idx))["weight_map"]
with open(f"{d}/{shard}", "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    have = set(json.loads(f.read(n))) - {"__metadata__"}
rest = sorted(k for k in wm if k not in have)
h, off = {}, 0
for k in rest:
    h[k] = {"dtype": "BF16", "shape": [1], "data_offsets": [off, off + 2]}
    off += 2
hb = json.dumps(h).encode()
hb += b" " * ((8 - len(hb) % 8) % 8)
with open(f"{d}/standins.safetensors", "wb") as f:
    f.write(struct.pack("<Q", len(hb)) + hb + b"\0" * off)
m = {k: shard for k in have}
m.update({k: "standins.safetensors" for k in rest})
json.dump({"metadata": {}, "weight_map": m}, open(f"{d}/model.safetensors.index.json", "w"))
print(f"{len(have)} tensors of the shard, {len(rest)} stand-ins")
