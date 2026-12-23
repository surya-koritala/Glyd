#!/usr/bin/env python3
"""The engine's rows of a page for the text (NAME.rows.bf16 of `towercheck --out`: the route its router picked, the main set then each tap's) against
transformers' own class's (docling_ref.py: NAME.{coarse,fine}.{bf16,f32}.npy), a set at a time, beside that class's bf16 run against its f32 run. The
engine's main rows are the class's times the text model's embedding multiplier (12), which the class's text model puts on every row it reads.
usage: compare_docling.py OUT_DIR NAME..."""
import sys
import numpy as np
out = sys.argv[1]
def fig(x, y):
    cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    return f"largest difference {np.abs(x - y).max() / np.abs(y).max():.2e} of the largest, cosine smallest {cos.min():.6f} mean {cos.mean():.6f}"
for name in sys.argv[2:]:
    raw = (np.fromfile(f"{out}/{name}.rows.bf16", dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
    for route in ("coarse", "fine"):
        b, f = (np.load(f"{out}/{name}.{route}.{t}.npy") for t in ("bf16", "f32"))
        if raw.size != f.size:
            continue
        n, d = f.shape[1], f.shape[2]
        b, f = b.copy(), f.copy()
        b[0], f[0] = 12 * b[0], 12 * f[0]
        ours = raw.reshape(f.shape)
        print(f"{name}: the {route} route, {n} rows of {d} in {f.shape[0]} sets")
        for s in range(f.shape[0]):
            print(f"  {'the main rows' if s == 0 else f'tap {s - 1}'}: engine vs class in f32: {fig(ours[s], f[s])}; class bf16 vs f32: {fig(b[s], f[s])}")
