#!/usr/bin/env python3
"""A line a switch of replies.sh's `flags` sessions: how many of 16 replies are the same tokens.

usage: flags.py OUT_DIR DEFAULT_ALONE.json TAG...
Columns: 16 at once against alone, each on a new server (group 0, then group 1); the second time on the same server against the first
(alone, then at once: group 1 on server a, group 0 on server b); alone under the switch against alone with no switch.
"""
import json, sys

d, base = sys.argv[1], json.load(open(sys.argv[2]))
ld = lambda tag, name: json.load(open("%s/%s-%s.json" % (d, tag, name)))
same = lambda a, b: sum(x["tokens"] == y["tokens"] for x, y in zip(a, b))
print("switch\tat once = alone, group 0\tgroup 1\talone again = alone\tat once again = at once (a)\t(b)\talone = alone with no switch")
for tag in sys.argv[3:]:
    a0, t1, a0w, t1w = (ld(tag + "-a", n) for n in ("alone-0-5-0", "together-1-5-1", "alone-0-5-2", "together-1-5-3"))
    t0, a1, t0w = (ld(tag + "-b", n) for n in ("together-0-5-0", "alone-1-5-1", "together-0-5-2"))
    print("%s\t%d\t%d\t%d\t%d\t%d\t%d" % (tag, same(a0, t0), same(a1, t1), same(a0, a0w), same(t1, t1w), same(t0, t0w), same(a0, base)))
