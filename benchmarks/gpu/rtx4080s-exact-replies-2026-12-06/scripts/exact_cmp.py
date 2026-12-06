#!/usr/bin/env python3
"""Each ask of the servers' files against the reference of its group, draw and turn (REFDIR/alone-G-D-T.json): the replies whose tokens are the
reference's, and those whose every listed log-probability is too (the chosen token's and the five likeliest at each step, as the server printed them).

usage: exact_cmp.py REFDIR FILE...     prints a line a file: tag, way, group, draw, turn, replies, tokens the same, log-probabilities the same,
                                       the steps compared, the prompt tokens found in the cache
"""
import json, os, sys
ref_dir = sys.argv[1]
print("file\tway\tgroup\tdraw\tturn\treplies\ttokens the same\tevery listed log-probability the same\tsteps\tfirst step that differs\tprompt tokens found in the cache")
tot = [0, 0, 0]
for f in sys.argv[2:]:
    name = os.path.basename(f)[:-5]
    way, g, draw, turn = name.split("-")[-4:]
    ref = json.load(open("%s/alone-%s-%s-%s.json" % (ref_dir, g, draw, turn)))
    got = json.load(open(f))
    same = lps = steps = 0
    first = []
    for r, x in zip(ref, got):
        if "error" in x or "error" in r:
            first.append("failed")
            continue
        steps += len(r["ids"])
        t = r["ids"] == x["ids"] and len(r["ids"]) > 0
        l = t and r["lps"] == x["lps"] and r["top"] == x["top"]
        same += t; lps += l
        if not l:
            k = next((i for i in range(min(len(r["ids"]), len(x["ids"]))) if r["ids"][i] != x["ids"][i] or r["lps"][i] != x["lps"][i] or r["top"][i] != x["top"][i]), -1)
            first.append(str(k))
    cached = sum(((x.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) for x in got if "error" not in x)
    tot[0] += len(ref); tot[1] += same; tot[2] += lps
    print("%s\t%s\t%s\t%s\t%s\t%d\t%d\t%d\t%d\t%s\t%d" % (name, way, g, "greedy" if draw == "g" else "seed, 0.8", turn, len(ref), same, lps, steps, ",".join(first) or "-", cached))
print("# all: %d replies, %d with the reference's tokens, %d with every listed log-probability the reference's" % tuple(tot))
