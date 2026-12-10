# A directory towercheck reads the release's audio tower from: the release's config, processor settings, tokenizer and index; the audio tower's 72
# tensors read by range from the shards that hold them (each shard's header read first); every other tensor a one-value stand-in, which no check reads.
import json, struct, subprocess, sys
d, url = sys.argv[1], sys.argv[2]
idx = json.load(open(f"{d}/model.safetensors.index.json"))
wm = idx["weight_map"]
audio = sorted(n for n in wm if n.startswith("model.audio_tower."))
def get(path, start, end, out):
    subprocess.run(["curl", "-sfL", "-r", f"{start}-{end}", "-o", out, f"{url}/{path}"], check=True)
heads = {}
for shard in sorted({wm[n] for n in audio}):
    get(shard, 0, 7, f"{d}/len.bin")
    n = struct.unpack("<Q", open(f"{d}/len.bin", "rb").read())[0]
    get(shard, 8, 8 + n - 1, f"{d}/head.json")
    heads[shard] = (n, json.load(open(f"{d}/head.json")))
def header(tensors):
    h, off = {}, 0
    for name, dtype, shape, nbytes in tensors:
        h[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + nbytes]}
        off += nbytes
    hb = json.dumps(h).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    return struct.pack("<Q", len(hb)) + hb
parts = []
for name in audio:
    n, h = heads[wm[name]]
    t = h[name]
    a, b = t["data_offsets"]
    get(wm[name], 8 + n + a, 8 + n + b - 1, f"{d}/part.bin")
    parts.append((name, t["dtype"], t["shape"], open(f"{d}/part.bin", "rb").read()))
    assert len(parts[-1][3]) == b - a
with open(f"{d}/audio.safetensors", "wb") as f:
    f.write(header([(n, dt, sh, len(x)) for n, dt, sh, x in parts]))
    for p in parts:
        f.write(p[3])
others = sorted(n for n in wm if n not in audio)
open(f"{d}/stand-in.safetensors", "wb").write(header([(n, "BF16", [1], 2) for n in others]) + b"\0\0" * len(others))
json.dump({"metadata": idx.get("metadata", {}), "weight_map": {n: ("audio.safetensors" if n in audio else "stand-in.safetensors") for n in wm}}, open(f"{d}/model.safetensors.index.json", "w"))
print(len(audio), "audio tensors,", sum(len(p[3]) for p in parts), "bytes;", len(others), "stand-ins")
