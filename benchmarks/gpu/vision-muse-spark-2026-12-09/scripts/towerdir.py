# A directory towercheck reads the release's vision tower from: the release's config, processor settings and tokenizer; its index of every tensor;
# the tower and adapter (shard 65 as released) and the projection (its bytes read from shard 1 by range); every other tensor a one-value stand-in,
# which no check reads (the description is held to the index's names alone; the tower's tensors to their shapes).
import json, struct, subprocess, sys
d, url = sys.argv[1], sys.argv[2]
idx = json.load(open(f"{d}/model.safetensors.index.json"))
wm = idx["weight_map"]
# the projection's bytes, by range, from shard 1 (its header's offsets)
h1 = json.load(open(f"{d}/head-00001.json"))
p = h1["model.vision_projection.weight"]
start = 8 + int(open(f"{d}/len-00001").read()) + p["data_offsets"][0]
end = 8 + int(open(f"{d}/len-00001").read()) + p["data_offsets"][1] - 1
subprocess.run(["curl", "-sfL", "-r", f"{start}-{end}", "-o", f"{d}/proj.bin", f"{url}/model-00001-of-00065.safetensors"], check=True)
def write(path, tensors):
    header, off = {}, 0
    for name, dtype, shape, nbytes in tensors:
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return struct.pack("<Q", len(hb)) + hb
proj = open(f"{d}/proj.bin", "rb").read()
assert len(proj) == 8192 * 4096 * 2
open(f"{d}/proj.safetensors", "wb").write(write(None, [("model.vision_projection.weight", "BF16", [8192, 4096], len(proj))]) + proj)
others = sorted(n for n, f in wm.items() if f not in ("model-00065-of-00065.safetensors",) and n != "model.vision_projection.weight")
open(f"{d}/stand-in.safetensors", "wb").write(write(None, [(n, "BF16", [1], 2) for n in others]) + b"\0\0" * len(others))
new = {n: ("proj.safetensors" if n == "model.vision_projection.weight" else f if f == "model-00065-of-00065.safetensors" else "stand-in.safetensors") for n, f in wm.items()}
json.dump({"metadata": idx.get("metadata", {}), "weight_map": new}, open(f"{d}/model.safetensors.index.json", "w"))
print(len(others), "stand-ins;", sum(1 for f in new.values() if f.startswith("model-")), "tensors of shard 65")
