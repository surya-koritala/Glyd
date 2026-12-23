#!/usr/bin/env python3
"""The release's tower alone in a directory: its config, processor settings, chat template and tokenizer, and the tensors of its tower (every name with one
of the prefixes said) fetched by their byte ranges out of the release's shards into one file (tower.safetensors), beside a one-value stand-in for every
other tensor (standins.safetensors) and an index over both: `towercheck` then reads the release's config as it is, and no check reads a stand-in.
The standard library alone. usage: towerdir.py REPO REVISION DIR PREFIX..."""
import json, os, struct, sys, urllib.error, urllib.request

repo, rev, out, prefixes = sys.argv[1], sys.argv[2], sys.argv[3], tuple(sys.argv[4:])
base = f"https://huggingface.co/{repo}/resolve/{rev}/"
os.makedirs(out, exist_ok=True)


def get(name, first=None, last=None):
    r = urllib.request.Request(base + name, headers={} if first is None else {"Range": f"bytes={first}-{last}"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(r, timeout=120) as f:
                b = f.read()
            if first is None or len(b) == last - first + 1:
                return b
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            pass
    raise SystemExit(f"{name}: not fetched")


for f in ["config.json", "generation_config.json", "processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json", "tokenizer.json",
          "tokenizer_config.json", "chat_template.jinja", "special_tokens_map.json", "tiktoken.model"]:
    b = get(f)
    if b is not None:
        open(f"{out}/{f}", "wb").write(b)
wm = json.loads(get("model.safetensors.index.json"))["weight_map"]
want = sorted(k for k in wm if k.startswith(prefixes))
got, off, blobs = {}, 0, []
for shard in sorted({wm[k] for k in want}):
    n = struct.unpack("<Q", get(shard, 0, 7))[0]
    h = json.loads(get(shard, 8, 7 + n))
    mine = sorted((k for k in want if wm[k] == shard), key=lambda k: h[k]["data_offsets"][0])
    # (runs of neighbouring tensors in one request, up to 256 MB)
    i = 0
    while i < len(mine):
        a, b = h[mine[i]]["data_offsets"]
        j = i + 1
        while j < len(mine) and h[mine[j]]["data_offsets"][0] == b and h[mine[j]]["data_offsets"][1] - a <= 256 << 20:
            b = h[mine[j]]["data_offsets"][1]
            j += 1
        raw = get(shard, 8 + n + a, 8 + n + b - 1)
        for k in mine[i:j]:
            s, e = h[k]["data_offsets"]
            blobs.append(raw[s - a:e - a])
            got[k] = {"dtype": h[k]["dtype"], "shape": h[k]["shape"], "data_offsets": [off, off + e - s]}
            off += e - s
        i = j


def write(path, header, parts):
    hb = json.dumps(header).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb)
        for p in parts:
            f.write(p)


write(f"{out}/tower.safetensors", got, blobs)
rest = sorted(k for k in wm if k not in got)
write(f"{out}/standins.safetensors", {k: {"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]} for i, k in enumerate(rest)}, [b"\0" * (2 * len(rest))])
json.dump({"metadata": {}, "weight_map": {**{k: "tower.safetensors" for k in got}, **{k: "standins.safetensors" for k in rest}}},
          open(f"{out}/model.safetensors.index.json", "w"))
print(f"{repo} at {rev}: {len(got)} tensors of the tower, {off} bytes; {len(rest)} stand-ins")
