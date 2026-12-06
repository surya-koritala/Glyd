#!/usr/bin/env python3
"""The record's first table from results.tsv (summarize.py's): a configuration's before (`-base`) and after (`-new`) rows and the change.

usage: table.py results.tsv
"""
import sys

lines = open(sys.argv[1]).read().splitlines()
head = lines[0].split("\t")
rows = {r["config"]: r for r in (dict(zip(head, l.split("\t"))) for l in lines[1:])}
NAMES = [("swash-penguin", "Granite Swash 3B, penguin"), ("swash-kestrel", "Granite Swash 3B, kestrel"), ("mellum-kestrel", "Mellum 2.1 12B, kestrel"),
         ("granite-penguin", "Granite 4.2 3B, penguin")]


def med(cell):
    return float(cell.split(" ")[0])


def change(b, a, lower_better):
    d = (a - b) / b * 100
    if abs(d) < 1.0:
        return "level (%+.1f%%)" % d
    return "%+.0f%%" % d if abs(d) >= 10 else "%+.1f%%" % d


cols = [("long_ttft_s", "%.3f", 1, True), ("long_prompt_tps", "%.0f", 1, False), ("mid_ttft_s", "%.1f", 1000, True), ("mid_prompt_tps", "%.0f", 1, False),
        ("short_ttft_s", "%.1f", 1000, True), ("short_decode_tps", "%.1f", 1, False), ("long_decode_tps", "%.1f", 1, False), ("x16_total_tps", "%.0f", 1, False),
        ("x16_ttft_p50_s", "%.1f", 1000, True), ("x16_ttft_p95_s", "%.1f", 1000, True)]
print("| Model and level | | 6,000-token prompt: first token, s | prompt, tokens/s | 2,000-token prompt: first token, ms | prompt, tokens/s | 100-token prompt: "
      "first token, ms | decode, tokens/s | decode after the 6,000-token prompt, tokens/s | 16 users: all users' decode, tokens/s | first token p50, ms | p95, ms |")
print("| :--- | :--- | " + " | ".join("---:" for _ in cols) + " |")
for key, name in NAMES:
    b, a = rows.get(key + "-base"), rows.get(key + "-new")
    if not b or not a:
        continue
    for label, r in (("before", b), ("after", a)):
        print("| %s | %s | " % (name if label == "before" else "", label) + " | ".join(f % (med(r[c]) * k) for c, f, k, _ in cols) + " |")
    print("| | change | " + " | ".join(change(med(b[c]), med(a[c]), lb) for c, _, _, lb in cols) + " |")
