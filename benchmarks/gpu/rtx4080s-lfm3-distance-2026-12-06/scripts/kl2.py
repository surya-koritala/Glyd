# KL between rows of next-token distributions from the runs' files, in the release check's own measure: KL(P || Q) over P's 64 likeliest tokens with the
# rest as one bin. A source is NAME@DIR (DIR/NAME-I.f32: full rows of logits, the measuring build's), bf16(NAME@DIR) (those logits rounded to bf16), or
# ll@DIR (DIR/ll-I.ids and .lp: llama.cpp's K likeliest tokens and their log-probabilities; a token of P's 64 outside Q's K takes Q's smallest listed
# log-probability, and is counted). usage: kl2.py T FLOOR_SOURCE [--seq] [--rows I] PAIRS...   (a pair is P:Q)
# Prints a pair a line: rows, mean, median, largest, the mean, the median, the 95th percentile and the largest in floors and the rows past 30 and 100 floors (the floor: FLOOR_SOURCE's rows from themselves rounded to bf16, mean),
# the rows whose likeliest token is the same, tokens of P's 64 that Q did not list; with --seq each sequence's mean, with --rows I sequence I's rows.
import sys, glob, numpy as np
a = sys.argv[1:]
T = int(a.pop(0)); floor_src = a.pop(0)
per_seq = "--seq" in a
if per_seq: a.remove("--seq")
rows_of = None
if "--rows" in a:
    i = a.index("--rows"); rows_of = int(a[i + 1]); del a[i:i + 2]
def bf16(x):
    b = x.astype("<f4").view("<u4").astype(np.uint64)
    return ((b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000).astype("<u4").view("<f4")
def lsm(x):
    x = x.astype(np.float64); m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
cache = {}
def load(spec):
    if spec in cache: return cache[spec]
    r = spec.startswith("bf16(")
    s = spec[5:-1] if r else spec
    name, d = s.split("@")
    if name == "ll":
        n = len(glob.glob("%s/ll-*.ids" % d)); assert n, spec
        ids = np.concatenate([np.fromfile("%s/ll-%d.ids" % (d, i), "<i4").reshape(T, -1) for i in range(n)])
        lp = np.concatenate([np.fromfile("%s/ll-%d.lp" % (d, i), "<f4").reshape(T, -1) for i in range(n)]).astype(np.float64)
        v = ("ll", ids, lp)
    else:
        n = len(glob.glob("%s/%s-*.f32" % (d, name))); assert n, spec
        x = np.concatenate([np.fromfile("%s/%s-%d.f32" % (d, name, i), "<f4").reshape(T, -1) for i in range(n)])
        v = ("full", lsm(bf16(x) if r else x))
    cache[spec] = v
    return v
def top64(p):
    if p[0] == "ll": return p[1][:, :64], p[2][:, :64]
    top = np.argsort(-p[1], 1, kind="stable")[:, :64]
    return top, np.take_along_axis(p[1], top, 1)
def at(q, ids):
    if q[0] == "full": return np.take_along_axis(q[1], ids, 1), 0
    out = np.empty(ids.shape); miss = 0
    for r in range(ids.shape[0]):
        m = dict(zip(q[1][r].tolist(), q[2][r].tolist())); low = q[2][r].min()
        for j, t in enumerate(ids[r].tolist()):
            if t in m: out[r, j] = m[t]
            else: out[r, j] = low; miss += 1
    return out, miss
def kl(ps, qs):
    p, q = load(ps), load(qs)
    ids, tp = top64(p); tq, miss = at(q, ids)
    k = (np.exp(tp) * (tp - tq)).sum(1)
    pt, qt = np.clip(1 - np.exp(tp).sum(1), 0, None), np.clip(1 - np.exp(tq).sum(1), 0, None)
    k = np.maximum(k + np.where(pt > 1e-9, pt * np.log(np.maximum(pt, 1e-300) / np.maximum(qt, 1e-300)), 0), 0)
    qbest = q[1][:, 0] if q[0] == "ll" else q[1].argmax(1)
    return k, int((ids[:, 0] == qbest).sum()), miss
fl = kl(floor_src, "bf16(%s)" % floor_src)[0].mean()
print("# the grid floor of these rows (%s from itself with its logits rounded to bf16, mean): %.2e" % (floor_src, fl))
print("P\tQ\trows\tKL mean\tKL median\tKL max\tmean, floors\tmedian, floors\t95th percentile, floors\tmax, floors\trows past 30 floors\tpast 100\tbest token same\tnot listed" + ("\teach sequence's mean" if per_seq else ""))
for pair in a:
    ps, qs = pair.split(":")
    k, same, miss = kl(ps, qs)
    line = "%s\t%s\t%d\t%.2e\t%.2e\t%.2e\t%.1f\t%.1f\t%.1f\t%.0f\t%d\t%d\t%d/%d\t%d" % (ps, qs, len(k), k.mean(), np.median(k), k.max(), k.mean() / fl, np.median(k) / fl, np.percentile(k, 95) / fl, k.max() / fl, (k > 30 * fl).sum(), (k > 100 * fl).sum(), same, len(k), miss)
    if per_seq: line += "\t" + " ".join("%.1e" % v for v in k.reshape(-1, T).mean(1))
    print(line)
    if rows_of is not None:
        print("#   sequence %d, its rows: " % rows_of + " ".join("%.1e" % v for v in k.reshape(-1, T)[rows_of]))
