# A directory towercheck reads Mistral Large's vision tower and projector from, without the text model: the release's config, processor settings and tokenizer; its
# index; the tower's and the projector's tensors in one file (tower.safetensors), their bytes read by range from the shards that hold them (each shard's runs of
# tower tensors one request each); every other tensor a one-value stand-in, which no check reads.
# usage: towerdir.py DIR URL   (DIR holds index.json, the release's consolidated.safetensors.index.json; URL the release's resolve/REVISION)
import json, struct, subprocess, sys

d, url = sys.argv[1], sys.argv[2]
wm = json.load(open(f"{d}/index.json"))["weight_map"]
tower = lambda n: n.startswith(("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."))


def fetch(shard, lo, hi, out):
    subprocess.run(["curl", "-sfL", "-r", f"{lo}-{hi - 1}", "-o", out, f"{url}/{shard}"], check=True)
    return open(out, "rb").read()


def header(tensors):
    h, off = {}, 0
    for name, dtype, shape, nbytes in tensors:
        h[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(h).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return struct.pack("<Q", len(hb)) + hb


parts = []
for shard in sorted({f for n, f in wm.items() if tower(n)}):
    n = struct.unpack("<Q", fetch(shard, 0, 8, f"{d}/len.bin"))[0]
    h = json.loads(fetch(shard, 8, 8 + n, f"{d}/head.json"))
    h.pop("__metadata__", None)
    mine = sorted((v["data_offsets"], k, v) for k, v in h.items() if tower(k))
    # (runs of tensors that lie end to end: one request a run)
    runs, cur = [], [mine[0]]
    for m in mine[1:]:
        if m[0][0] == cur[-1][0][1]:
            cur.append(m)
        else:
            runs.append(cur)
            cur = [m]
    runs.append(cur)
    for run in runs:
        lo, hi = run[0][0][0], run[-1][0][1]
        blob = fetch(shard, 8 + n + lo, 8 + n + hi, f"{d}/run.bin")
        assert len(blob) == hi - lo, (shard, lo, hi, len(blob))
        for (a, b), k, v in run:
            parts.append((k, v["dtype"], v["shape"], blob[a - lo : b - lo]))
    print(shard, len(mine), "tensors in", len(runs), "runs")
assert sorted(p[0] for p in parts) == sorted(n for n in wm if tower(n)), "the tower's tensors are the index's"
with open(f"{d}/tower.safetensors", "wb") as f:
    f.write(header([(k, t, s, len(b)) for k, t, s, b in parts]))
    for p in parts:
        f.write(p[3])
others = sorted(n for n in wm if not tower(n))
open(f"{d}/stand-in.safetensors", "wb").write(header([(n, "BF16", [1], 2) for n in others]) + b"\0\0" * len(others))
json.dump({"metadata": {}, "weight_map": {n: "tower.safetensors" if tower(n) else "stand-in.safetensors" for n in wm}}, open(f"{d}/model.safetensors.index.json", "w"))
print(len(parts), "tensors of the tower;", len(others), "stand-ins")
