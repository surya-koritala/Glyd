#!/usr/bin/env python3
"""The engine's rows of an image for the text (NAME.rows.bf16 of `towercheck --out`) against the release's own model class's (features_ref.py: in
bf16 and in f32 on the CPU): the largest difference of a value over the largest magnitude of the f32 rows, and the rows' cosine similarity (the
smallest and the mean), beside the same figures of the release's bf16 run against its f32 run (its own noise floor).
usage: compare_rows.py ROWS_BF16 FEATURES_BF16_NPY FEATURES_F32_NPY"""
import sys
import numpy as np
rows, fb, ff = sys.argv[1:4]
raw = np.fromfile(rows, dtype=np.uint16).astype(np.uint32) << 16
ours = raw.view(np.float32)
b, f = np.load(fb), np.load(ff)
ours = ours.reshape(f.shape)
scale = np.abs(f).max()
def fig(x, y):
    cos = (x * y).sum(1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1))
    return np.abs(x - y).max() / scale, cos.min(), cos.mean()
for name, (x, y) in {"engine vs the release's class in f32": (ours, f), "engine vs the release's class in bf16": (ours, b),
                     "the release's class: bf16 vs f32 (its noise floor)": (b, f)}.items():
    d, cmin, cmean = fig(x, y)
    print(f"{name}: largest difference {d:.3e} of the largest magnitude; cosine of the rows: smallest {cmin:.6f}, mean {cmean:.6f}")
