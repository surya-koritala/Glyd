#!/usr/bin/env python3
"""A picture with a photograph's statistics, made here (no outside picture): a sky's gradient over hills of layered value noise, a sun with a
soft halo, a lake that mirrors them with ripples, grass of fine texture in front, and sensor-like grain over all. 1024 x 683 pixels by default,
written as a PNG (the record's JPEG is this file saved by PIL at quality 90). Standard library only; the same picture each run.
usage: make_photo.py OUT [W H]"""
import math, struct, sys, zlib

W, H = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1024, 683)

def rnd(i, j, s):
    x = (i * 374761393 + j * 668265263 + s * 2147483647) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFF) / 65535.0

def noise(x, y, s):
    i, j = math.floor(x), math.floor(y)
    fx, fy = x - i, y - j
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a, b, c, d = rnd(i, j, s), rnd(i + 1, j, s), rnd(i, j + 1, s), rnd(i + 1, j + 1, s)
    return a + (b - a) * fx + (c - a) * fy + (a - b - c + d) * fx * fy

def fbm(x, y, s, octaves=5):
    v, amp, tot = 0.0, 1.0, 0.0
    for o in range(octaves):
        v += amp * noise(x * (1 << o), y * (1 << o), s + o)
        tot += amp
        amp *= 0.5
    return v / tot

horizon = 0.56 * H
ridge = [horizon - (0.22 * H) * fbm(x / (0.23 * W), 0.0, 11) for x in range(W)]
near = [horizon - (0.10 * H) * fbm(x / (0.12 * W), 3.0, 29) + 0.03 * H for x in range(W)]
sx, sy = 0.72 * W, 0.2 * H

def scene(x, y):
    t = y / horizon
    sky = (70 + 110 * t, 120 + 95 * t, 200 + 40 * t)
    cloud = max(0.0, fbm(x / (0.2 * W), y / (0.07 * H), 53) - 0.52) * 3.0
    sky = tuple(c + (245 - c) * min(1.0, cloud) for c in sky)
    d = math.hypot(x - sx, y - sy) / (0.045 * W)
    glow = math.exp(-d * d * 0.35)
    sky = (sky[0] + (255 - sky[0]) * glow, sky[1] + (238 - sky[1]) * glow, sky[2] + (190 - sky[2]) * glow)
    if y >= near[x]:
        g = fbm(x / (0.03 * W), y / (0.03 * H), 71)
        return (40 + 50 * g, 75 + 70 * g, 45 + 30 * g)
    if y >= ridge[x]:
        g = fbm(x / (0.05 * W), y / (0.05 * H), 91)
        haze = (y - ridge[x]) / (0.25 * H)
        return (95 + 40 * g - 20 * haze, 105 + 45 * g - 10 * haze, 135 + 30 * g - 30 * haze)
    return sky

rows = []
for y in range(H):
    row = bytearray([0])
    for x in range(W):
        if y < horizon:
            px = scene(x, y)
        elif y < 0.82 * H:
            # the lake: the scene above mirrored, darker, shifted by ripples
            ry = horizon - (y - horizon) * 0.9
            rx = x + 6.0 * math.sin(y * 0.35 + 3.0 * fbm(x / (0.1 * W), y / (0.02 * H), 5))
            px = scene(int(min(W - 1, max(0, rx))), max(0.0, ry))
            px = (px[0] * 0.72 + 8, px[1] * 0.78 + 14, px[2] * 0.85 + 22)
        else:
            # grass: blades of fine texture, lighter toward the front
            g = fbm(x / (0.012 * W), y / (0.05 * H), 131, 4)
            blade = 0.5 + 0.5 * math.sin(x * 1.7 + 9.0 * g)
            f = (y - 0.82 * H) / (0.18 * H)
            px = (50 + 60 * g * blade + 25 * f, 95 + 85 * g * blade + 30 * f, 35 + 30 * g)
        grain = (rnd(x, y, 977) - 0.5) * 14.0
        row += bytes(max(0, min(255, int(c + grain + (rnd(x, y, 311 + k) - 0.5) * 6.0))) for k, c in enumerate(px))
    rows.append(bytes(row))

def chunk(tag, data):
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(b"".join(rows), 9)) + chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
