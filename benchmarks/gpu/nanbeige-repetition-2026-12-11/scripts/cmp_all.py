# cmp.py over every row: for each of Glyd's 44 layers as they run, the rows whose relative L2 distance from transformers' float32 run is more than
# FACTOR times the bfloat16 run's and above FLOOR; the first such (layer, position); and each layer's median and largest distance, Glyd's and bf16's.
# usage: python -I cmp_all.py DUMP T REF_F32.pt REF_BF16.pt [FACTOR] [FLOOR]
import struct, sys, torch
dump, T = sys.argv[1], int(sys.argv[2])
fac = float(sys.argv[5]) if len(sys.argv) > 5 else 2.0
floor = float(sys.argv[6]) if len(sys.argv) > 6 else 0.03
f32, b16 = torch.load(sys.argv[3])["res"], torch.load(sys.argv[4])["res"]
raw = open(dump, "rb").read()
recs, o = [], 0
while o < len(raw):
    l, n, r, w = struct.unpack_from("<4I", raw, o); o += 16
    if n == T and r == T:
        x = torch.frombuffer(bytearray(raw[o:o + 2 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
        d = torch.frombuffer(bytearray(raw[o + 2 * r * w:o + 4 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
        recs.append((l, x, d))
    o += 4 * r * w
recs = recs[-44:]
assert [rc[0] for rc in recs] == list(range(44))
L = 22
first = None
print(f"T={T}; per layer: Glyd's and bf16's relative L2 distance from float32 over the rows (median, max at its position), rows past {fac}x bf16 and {floor}")
for l, x, d in recs:
    g = x if l == L - 1 else (x + d).to(torch.bfloat16).float()
    k = l if l < L - 1 else (L if l == L - 1 else l + 1)
    a, b = f32[k], b16[k]
    gd = (g - a).norm(dim=-1) / a.norm(dim=-1)
    bd = (b - a).norm(dim=-1) / a.norm(dim=-1)
    bad = ((gd > fac * bd) & (gd > floor)).nonzero().flatten().tolist()
    if bad and first is None:
        first = (l, bad[0])
    gm, gi = gd.max(0)
    bm, bi = bd.max(0)
    tag = f"p{l // L}.{l % L:<2}" + ("n" if l == L - 1 else " ")
    print(f"{tag} glyd med {gd.median():.4f} max {gm:.4f}@{int(gi)}  bf16 med {bd.median():.4f} max {bm:.4f}@{int(bi)}  apart {len(bad)}: {bad[:12]}")
print("first apart (layer as run, position):", first)
