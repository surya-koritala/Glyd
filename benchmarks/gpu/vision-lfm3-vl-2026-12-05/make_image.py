#!/usr/bin/env python3
"""The test image of this record, made here (no outside picture): a red disc, a blue square and a green triangle on a pale ground with a
grey ramp along its foot, 500 x 375 pixels (neither side a multiple of a block of patches, so every reader resizes it). Standard library only."""
import struct, sys, zlib

# (a second size, larger than the engine's default bound of 1,048,576 pixels, so that it is resized down: `make_image.py OUT 1500 1125`)
W, H = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (500, 375)
K = W / 500
rows = []
for y in range(H):
    row = bytearray([0])
    for x in range(W):
        px = (244, 240, 230)
        if y >= 330 * K:
            g = x * 255 // (W - 1)
            px = (g, g, g)
        elif (x - 110 * K) ** 2 + (y - 120 * K) ** 2 <= (70 * K) ** 2:
            px = (214, 40, 40)
        elif 210 * K <= x < 330 * K and 60 * K <= y < 180 * K:
            px = (38, 70, 200)
        elif 200 * K <= y < 310 * K and abs(x - 400 * K) <= (y - 200 * K) * 60 / 110:
            px = (40, 160, 70)
        row += bytes(px)
    rows.append(bytes(row))

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")
open(sys.argv[1] if len(sys.argv) > 1 else "shapes.png", "wb").write(png)
