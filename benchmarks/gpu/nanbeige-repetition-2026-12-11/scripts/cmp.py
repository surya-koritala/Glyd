# Glyd's residual after each layer (GLYD_NB991_DUMP: X and D of the pass's last 8 rows) against transformers' float32 and bfloat16 runs (ref.py),
# layer by layer: the relative L2 distance ||a - f32|| / ||f32|| of each row, bf16's beside Glyd's as the noise a bf16 run has.
# usage: python -I cmp.py DUMP T REF_F32.pt REF_BF16.pt
import struct, sys, torch
dump, T = sys.argv[1], int(sys.argv[2])
f32, b16 = torch.load(sys.argv[3]), torch.load(sys.argv[4])
raw = open(dump, "rb").read()
recs, o = [], 0
while o < len(raw):
    l, n, r, w = struct.unpack_from("<4I", raw, o); o += 16
    x = torch.frombuffer(bytearray(raw[o:o + 2 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w); o += 2 * r * w
    d = torch.frombuffer(bytearray(raw[o:o + 2 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w); o += 2 * r * w
    recs.append((l, n, x, d))
recs = [rc for rc in recs if rc[1] == T][-44:]
assert len(recs) == 44 and [rc[0] for rc in recs] == list(range(44)), [rc[:2] for rc in recs]
L = 22
def ref_index(l):  # torch's res: pass 0 layers 0..21, pass 0 norm, pass 1 layers 0..21, final norm
    if l < L - 1: return l
    if l == L - 1: return L          # Glyd's X after the between-pass norm
    return l + 1
def glyd_res(l, x, d):
    return x if l == L - 1 else (x + d).to(torch.bfloat16).float()
rows = f32["res"].shape[1]
print(f"T={T}, rows {T - rows}..{T - 1}; relative L2 distance from transformers float32, Glyd | transformers bfloat16, by row")
print("layer  " + "  ".join(f"{T - rows + i:>13}" for i in range(rows)))
for l, n, x, d in recs:
    g = glyd_res(l, x, d)
    k = ref_index(l)
    a, b = f32["res"][k], b16["res"][k]
    gd = ((g - a).norm(dim=-1) / a.norm(dim=-1)).tolist()
    bd = ((b - a).norm(dim=-1) / a.norm(dim=-1)).tolist()
    tag = f"p{l // L}.{l % L:<2}" + ("n" if l == L - 1 else " ")
    print(f"{tag} " + "  ".join(f"{u:6.4f}|{v:6.4f}" for u, v in zip(gd, bd)))
