#!/usr/bin/env python3
"""A row's values after each operation in two passes (a development build's GLYD_OP_DUMP files): where they first differ.

usage: opdiff.py passes FILE                                  each pass of the file: its number, its rows, its lines
       opdiff.py FILE_A PASS_A ROW_A FILE_B PASS_B ROW_B      row ROW_A of pass PASS_A against row ROW_B of pass PASS_B (a negative row: from the end)

A dump's line: pass, layer (-1 the first operation), the operation's place in the layer, its name, a slot of the executor, the slot's rows hashed
together, then each row's hash. Prints the operations in order with, for each slot whose row differs, the slot; then the first operation after
which any slot of the row differs and how many operations were the same before it.
"""
import sys
from collections import OrderedDict


def read(path):
    passes = OrderedDict()
    for l in open(path):
        f = l.split()
        if len(f) < 7:
            continue
        passes.setdefault(int(f[0]), []).append((f[1], f[2], f[3], f[4], f[6].split(",")))
    return passes


if sys.argv[1] == "passes":
    for n, ls in read(sys.argv[2]).items():
        print("pass %d: %d rows, %d lines, %d operations" % (n, max(len(x[4]) for x in ls), len(ls), len({x[:3] for x in ls})))
    sys.exit(0)

fa, pa, ra, fb, pb, rb = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6])
A, B = read(fa)[pa], read(fb)[pb]
assert [x[:4] for x in A] == [x[:4] for x in B], "the two passes ran other operations"
# (a slot is an operation's output where the row's hash in it changed at that operation, in either pass: the other slots hold what an earlier pass left)
same_ops, first, diff_ops, ops, names = 0, None, 0, [], {}
prev_a, prev_b = {}, {}
for x, y in zip(A, B):
    key = x[:3]
    if not ops or ops[-1][0] != key:
        ops.append([key, [], 0])
    try:
        hx, hy = x[4][ra], y[4][rb]
    except IndexError:
        continue
    # (the pass's first operation, a norm of the embedding's rows: nothing to tell its outputs by; the slots that hold the same there are its outputs)
    wrote = len(ops) > 1 and (prev_a.get(x[3]) != hx or prev_b.get(x[3]) != hy)
    prev_a[x[3]], prev_b[x[3]] = hx, hy
    if wrote:
        ops[-1][2] += 1
        if hx != hy:
            ops[-1][1].append(x[3])
by_name = {}
for key, slots, wrote in ops:
    n = by_name.setdefault(key[2], [0, 0])
    n[0] += 1
    if slots:
        n[1] += 1
        diff_ops += 1
        if first is None:
            first = (key, slots)
    elif first is None:
        same_ops += 1
print("%s pass %d row %d against %s pass %d row %d: %d operations" % (fa.split("/")[-1], pa, ra, fb.split("/")[-1], pb, rb, len(ops)))
if first is None:
    print("  every output of the row the same after every operation")
else:
    print("  the same after the first %d operations; first differs after layer %s operation %s (%s), slots %s; an output differs after %d operations in all"
          % (same_ops, first[0][0], first[0][1], first[0][2], ",".join(first[1]), diff_ops))
    print("  the operations up to there: " + " ".join("%s.%s:%s" % k for k, _, _ in ops[:same_ops + 1]))
