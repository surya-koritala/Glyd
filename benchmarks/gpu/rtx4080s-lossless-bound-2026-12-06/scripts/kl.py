# KL between the rows of logits written by ref.sh and tf.py. usage: kl.py T PAIRS... where a pair is P:Q, each NAME@DIR (NAME-I.f32 in DIR), or
# bf16(NAME@DIR): those rows rounded to the nearest bf16. Prints, for each pair, KL(P || Q) over the whole vocabulary (mean, median, largest), the check's
# own KL (P's 64 largest and the rest as one bin), the rows whose best token is the same, the largest difference of a logit among P's 64 largest, and
# P's own grid floor (the check's KL of P from P rounded to bf16, mean) with the check's KL mean and max in units of it.
import sys, glob, numpy as np, torch
T = int(sys.argv[1])
def load(spec):
    r = spec.startswith("bf16(")
    if r: spec = spec[5:-1]
    name, d = spec.split("@")
    fs = sorted(glob.glob("%s/%s-*.f32" % (d, name)), key=lambda f: int(f.rsplit("-", 1)[1][:-4]))
    assert fs, spec
    x = np.concatenate([np.fromfile(f, "<f4").reshape(T, -1) for f in fs])
    if r: x = torch.from_numpy(x).to(torch.bfloat16).float().numpy()
    return x
def k64of(p, lp, lq):
    top = np.argsort(-p, 1, kind="stable")[:, :64]
    tp, tq = np.take_along_axis(lp, top, 1), np.take_along_axis(lq, top, 1)
    k = (np.exp(tp) * (tp - tq)).sum(1)
    pt, qt = np.clip(1 - np.exp(tp).sum(1), 0, None), np.clip(1 - np.exp(tq).sum(1), 0, None)
    return np.maximum(k + np.where(pt > 1e-9, pt * np.log(np.maximum(pt, 1e-300) / np.maximum(qt, 1e-300)), 0), 0), top
def lsm(x):
    x = x.astype(np.float64); m = x.max(1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
cache = {}
def get(s):
    if s not in cache: cache[s] = load(s)
    return cache[s]
print("P\tQ\trows\tKL mean\tKL median\tKL max\tcheck's KL mean\tcheck's KL max\tbest token same\tmax |dlogit| top 64\tP on the bf16 grid\tQ on the bf16 grid")
for pair in sys.argv[2:]:
    ps, qs = pair.split(":")
    p, q = get(ps), get(qs)
    v = min(p.shape[1], q.shape[1])      # (an engine pads a vocabulary to the next 64 and masks the entries past it)
    p, q = p[:, :v], q[:, :v]
    assert p.shape == q.shape, (pair, p.shape, q.shape)
    lp, lq = lsm(p), lsm(q)
    kl = (np.exp(lp) * (lp - lq)).sum(1)
    k64, top = k64of(p, lp, lq)
    fl = k64of(p, lp, lsm(torch.from_numpy(p).to(torch.bfloat16).float().numpy()))[0].mean()
    dl = np.abs(np.take_along_axis(p, top, 1) - np.take_along_axis(q, top, 1)).max()
    grid = lambda x: "%.3f" % (torch.from_numpy(x).to(torch.bfloat16).float().numpy() == x).mean()
    print("%s\t%s\t%d\t%.2e\t%.2e\t%.2e\t%.2e\t%.2e\t%d/%d\t%.3f\t%s\t%s\t%.2e\t%.1f\t%.1f\t%.2f" % (ps, qs, len(kl), kl.mean(), np.median(kl), kl.max(), k64.mean(), k64.max(), (p.argmax(1) == q.argmax(1)).sum(), len(kl), dl, grid(p), grid(q), fl, k64.mean() / fl, k64.max() / fl, np.median(p.max(1))))
