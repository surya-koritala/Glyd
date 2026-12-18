#!/usr/bin/env python3
"""Two pictures of printed text for the record, made with Pillow's own font (no file of the system's): `note.png`, six short lines on a light page
(800 x 360: under 448 x 448 pixels' area, a thumbnail alone), and `page.png`, a page of forty lines (1000 x 1400: cut into slices).
usage: make_text.py OUT_DIR"""
import sys
from PIL import Image, ImageDraw, ImageFont

out = sys.argv[1]
font = ImageFont.load_default(size=28)
note = ["Invoice 2047", "Date: 18 December 2026", "Tea, green, 2 boxes    7.40", "Paper, A4, 1 ream      5.15", "Pencils, 12            2.30",
        "Total                 14.85"]
img = Image.new("RGB", (800, 360), (250, 248, 240))
d = ImageDraw.Draw(img)
for i, line in enumerate(note):
    d.text((40, 30 + 52 * i), line, fill=(20, 20, 20), font=font)
img.save(f"{out}/note.png")
words = ("the quick brown fox jumps over the lazy dog while seven small birds sing in the old oak tree beside a quiet river").split()
small = ImageFont.load_default(size=22)
page = Image.new("RGB", (1000, 1400), (255, 255, 255))
d = ImageDraw.Draw(page)
for i in range(40):
    line = f"{i + 1:2d}. " + " ".join(words[(i * 3 + k) % len(words)] for k in range(9))
    d.text((50, 30 + 33 * i), line, fill=(0, 0, 0), font=small)
page.save(f"{out}/page.png")
print("note.png 800 x 360, page.png 1000 x 1400")
