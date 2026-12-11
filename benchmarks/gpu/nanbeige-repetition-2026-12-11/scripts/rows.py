# The rows named: each layer's relative L2 distance from transformers' float32 run, Glyd's and bf16's; and the text around each row.
# usage: python -I rows.py DUMP T REF_F32.pt REF_BF16.pt SNAPSHOT IDS_JSON ROW,ROW,...
import json, struct, sys, torch
from tokenizers import Tokenizer
dump, T = sys.argv[1], int(sys.argv[2])
f32, b16 = torch.load(sys.argv[3])["res"], torch.load(sys.argv[4])["res"]
tok = Tokenizer.from_file(f"{sys.argv[5]}/tokenizer.json")
ids = json.load(open(sys.argv[6]))
rows = [int(r) for r in sys.argv[7].split(",")]
raw = open(dump, "rb").read()
recs, o = {}, 0
L = 22
while o < len(raw):
    l, n, r, w = struct.unpack_from("<4I", raw, o); o += 16
    if n == T and r == T:
        x = torch.frombuffer(bytearray(raw[o:o + 2 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
        d = torch.frombuffer(bytearray(raw[o + 2 * r * w:o + 4 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
        recs[l] = (x if l == L - 1 else (x + d).to(torch.bfloat16).float())[rows]
    o += 4 * r * w
for j, row in enumerate(rows):
    print(f"row {row}: token {ids[row]} {tok.decode([ids[row]])!r}; before it: {tok.decode(ids[max(0, row - 24):row])!r}")
print("layer  " + "  ".join(f"{r:>13}" for r in rows))
for l in range(2 * L):
    k = l if l < L - 1 else (L if l == L - 1 else l + 1)
    a, b, g = f32[k][rows], b16[k][rows], recs[l]
    gd = ((g - a).norm(dim=-1) / a.norm(dim=-1)).tolist()
    bd = ((b - a).norm(dim=-1) / a.norm(dim=-1)).tolist()
    print(f"p{l // L}.{l % L:<2} " + "  ".join(f"{u:6.4f}|{v:6.4f}" for u, v in zip(gd, bd)))
