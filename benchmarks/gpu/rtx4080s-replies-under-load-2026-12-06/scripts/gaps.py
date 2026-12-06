#!/usr/bin/env python3
"""Where replies part, and how near a tie the place was.

usage: gaps.py ALONE.json OTHER.json [OTHER.json ...]      each OTHER against ALONE (ask.py's files of one group, log-probabilities asked)
       gaps.py same A.json B.json [...]                    how many replies of each later file are A's, by text (no log-probabilities needed)

For each reply of OTHER whose tokens are not ALONE's: the first step where they part, the gap alone between the two likeliest tokens there
(nats), the same gap as OTHER saw it, and whether OTHER's token is the second likeliest alone. Then a line a file, and the gaps of all files.
A line a divergence: file, prompt, step, gap alone, gap in OTHER, alone's token, OTHER's token, second-likeliest-alone (1/0), how far OTHER's
token was behind the likeliest alone.
"""
import json, sys


def top2(d):
    v = sorted(d.values(), reverse=True)
    return v[0] - v[1]


if sys.argv[1] == "same":
    a = json.load(open(sys.argv[2]))
    for p in sys.argv[3:]:
        b = json.load(open(p))
        print("%s against %s: %d of %d replies the same text" % (p.split("/")[-1], sys.argv[2].split("/")[-1], sum(x["text"] == y["text"] for x, y in zip(a, b)), len(a)))
    sys.exit(0)

alone = json.load(open(sys.argv[1]))
allg, allb = [], []
for p in sys.argv[2:]:
    other = json.load(open(p))
    same = 0
    for i, (x, y) in enumerate(zip(alone, other)):
        if x["tokens"] == y["tokens"]:
            same += 1
            continue
        t = next((k for k, (s, r) in enumerate(zip(x["tokens"], y["tokens"])) if s != r), None)
        if t is None:
            continue
        ga, go = top2(x["top"][t]), top2(y["top"][t])
        second = sorted(x["top"][t], key=x["top"][t].get, reverse=True)[1] == y["tokens"][t]
        # (how far below the likeliest token alone the token OTHER chose was, alone: the gap that had to close; "-" where it is not among alone's five)
        behind = x["top"][t][x["tokens"][t]] - x["top"][t][y["tokens"][t]] if y["tokens"][t] in x["top"][t] else None
        allg.append(ga)
        allb.append(behind)
        print("%s\t%d\t%d\t%.5f\t%.5f\t%s\t%s\t%d\t%s" % (p.split("/")[-1], i, t, ga, go, json.dumps(x["tokens"][t]), json.dumps(y["tokens"][t]), second, "-" if behind is None else "%.5f" % behind))
    print("# %s against %s: %d of %d replies the same tokens" % (p.split("/")[-1], sys.argv[1].split("/")[-1], same, len(alone)))
if allg:
    allg.sort()
    q = lambda f: allg[min(len(allg) - 1, int(f * len(allg)))]
    print("# %d divergences: gap alone between the two likeliest, nats: least %.5f, median %.5f, 90th percentile %.5f, largest %.5f; under 0.01: %d, 0.01 to 0.05: %d, 0.05 to 0.1: %d, over 0.1: %d"
          % (len(allg), allg[0], q(0.5), q(0.9), allg[-1], sum(g < 0.01 for g in allg), sum(0.01 <= g < 0.05 for g in allg), sum(0.05 <= g < 0.1 for g in allg), sum(g >= 0.1 for g in allg)))
if allb:
    c = lambda lo, hi: sum(b is not None and lo <= b < hi for b in allb)
    print("# how far behind alone the token chosen instead was, nats: 0 (the same bf16 logit): %d, 0.0625: %d, 0.125: %d, 0.1875 to 0.25: %d, more: %d, not among alone's five: %d"
          % (c(-1, 0.01), c(0.01, 0.07), c(0.07, 0.13), c(0.13, 0.26), c(0.26, 1e9), sum(b is None for b in allb)))
# (every step of ALONE: how many places a reply has where the two likeliest are that near)
steps = [top2(s) for x in alone for s in (x["top"] or [])]
if steps:
    print("# alone, all %d steps: the two likeliest within 0.01 nat at %d, within 0.05 at %d, within 0.1 at %d"
          % (len(steps), sum(g < 0.01 for g in steps), sum(g < 0.05 for g in steps), sum(g < 0.1 for g in steps)))
