# One sequence of a run, row by row: KL(P || Q) over the whole vocabulary for each pair, P's largest logit and its lead. usage: rows.py T SEQ PAIRS...
import sys, numpy as np
T, i = int(sys.argv[1]), int(sys.argv[2])
def load(spec):
    name, d = spec.split("@")
    return np.fromfile("%s/%s-%d.f32" % (d, name, i), "<f4").reshape(T, -1)
def lsm(x):
    x = x.astype(np.float64); m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
cols = []
for pair in sys.argv[3:]:
    p, q = (load(s) for s in pair.split(":"))
    v = min(p.shape[1], q.shape[1]); p, q = p[:, :v], q[:, :v]
    lp, lq = lsm(p), lsm(q)
    cols.append((np.exp(lp) * (lp - lq)).sum(1))
p = load(sys.argv[3].split(":")[0]); s = np.sort(p, 1)
print("row\tlargest\tlead\t" + "\t".join(sys.argv[3:]))
for r in range(T):
    print("%d\t%.2f\t%.3f\t" % (r, s[r, -1], s[r, -1] - s[r, -2]) + "\t".join("%.2e" % c[r] for c in cols))
