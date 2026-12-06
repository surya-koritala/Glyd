#!/usr/bin/env python3
"""Replies by the request's place in the order the server took 16 requests begun together.

usage: byplace.py ALONE.json TOGETHER.json[:a,b] ...     (ask.py's files; :a,b: the a-th and b-th of the ids' order the other way round)
A line a place (1: the first taken): how many of the files' replies at that place are the reply alone, and the steps where the others part.
"""
import json, sys

alone = json.load(open(sys.argv[1]))
n = len(alone)
same, first = [0] * n, [[] for _ in range(n)]
for arg in sys.argv[2:]:
    path, _, swap = arg.partition(":")
    c = json.load(open(path))
    ids = [int(x["id"].split("-")[-1]) for x in c]
    order = sorted(range(n), key=lambda i: ids[i])
    if swap:
        a, b = (int(v) for v in swap.split(","))
        order[a], order[b] = order[b], order[a]
    for place, i in enumerate(order):
        if c[i]["tokens"] == alone[i]["tokens"]:
            same[place] += 1
        else:
            first[place].append(next(t for t, (p, q) in enumerate(zip(c[i]["tokens"], alone[i]["tokens"])) if p != q))
print("place\tthe reply alone, of %d servers\tthe steps where the others part" % (len(sys.argv) - 2))
for p in range(n):
    print("%d\t%d\t%s" % (p + 1, same[p], " ".join(map(str, first[p]))))
