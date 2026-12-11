#!/usr/bin/env python3
"""make_png.py OUT WIDTH HEIGHT: a picture of WIDTH x HEIGHT pixels (a sky to grass gradient, a red disc, a blue square, a green bar), written as an 8-bit RGB PNG
with the standard library alone."""
import struct, sys, zlib

out, w, h = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cx, cy, r = w * 0.3, h * 0.45, min(w, h) * 0.18
sq = (w * 0.55, h * 0.3, w * 0.55 + min(w, h) * 0.3, h * 0.3 + min(w, h) * 0.3)
rows = []
for y in range(h):
    t = y / max(h - 1, 1)
    sky = (int(110 + 80 * (1 - t)), int(160 + 60 * (1 - t)), int(230 - 120 * t)) if t < 0.7 else (60, int(150 - 40 * t), 50)
    row = bytearray()
    for x in range(w):
        p = sky
        if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
            p = (220, 30, 30)
        elif sq[0] <= x < sq[2] and sq[1] <= y < sq[3]:
            p = (30, 60, 220)
        elif h * 0.8 <= y < h * 0.85 and w * 0.1 <= x < w * 0.9:
            p = (30, 200, 60)
        row += bytes(p)
    rows.append(b"\0" + bytes(row))
def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows), 6)) + chunk(b"IEND", b"")
open(out, "wb").write(png)
print(out, w, h, len(png))
