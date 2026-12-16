# A directory towercheck reads the release's vision tower from: the release's config, processor settings and tokenizer; its index of every tensor; the
# tower, the adapter and the projection in one file (tower.safetensors), their bytes the two spans of the release's shards that hold them, read by range
# (t1.bin: shard 1's span, t2.bin: shard 2's; head1.json, head2.json: the shards' headers); every other tensor a one-value stand-in, which no check reads.
# usage: towerdir.py DIR   (DIR holds the files named above and index.json, the release's model.safetensors.index.json)
import json, struct, sys

d = sys.argv[1]
wm = json.load(open(f"{d}/index.json"))["weight_map"]
tower = lambda n: n.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."))


def header(tensors):
    h, off = {}, 0
    for name, dtype, shape, nbytes in tensors:
        h[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(h).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return struct.pack("<Q", len(hb)) + hb


parts = []
for i in (1, 2):
    h = json.load(open(f"{d}/head{i}.json"))
    h.pop("__metadata__", None)
    mine = sorted((v["data_offsets"], k, v) for k, v in h.items() if tower(k))
    lo = mine[0][0][0]
    blob = open(f"{d}/t{i}.bin", "rb").read()
    assert len(blob) == mine[-1][0][1] - lo, (i, len(blob))
    for (a, b), k, v in mine:
        parts.append((k, v["dtype"], v["shape"], blob[a - lo : b - lo]))
assert sorted(p[0] for p in parts) == sorted(n for n in wm if tower(n)), "the tower's tensors are the index's"
with open(f"{d}/tower.safetensors", "wb") as f:
    f.write(header([(k, t, s, len(b)) for k, t, s, b in parts]))
    for p in parts:
        f.write(p[3])
others = sorted(n for n in wm if not tower(n))
open(f"{d}/stand-in.safetensors", "wb").write(header([(n, "BF16", [1], 2) for n in others]) + b"\0\0" * len(others))
json.dump({"metadata": {}, "weight_map": {n: "tower.safetensors" if tower(n) else "stand-in.safetensors" for n in wm}}, open(f"{d}/model.safetensors.index.json", "w"))
print(len(parts), "tensors of the tower;", len(others), "stand-ins")
