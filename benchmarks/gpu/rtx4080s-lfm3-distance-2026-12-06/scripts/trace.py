# Two runs of the CPU reference on the same sequences, block by block (the measuring build's GLYD_REF_TRACE: x the residual before each block and after the
# last, h a block's normed input, o its body's output, p its output after the block's post-norm). A the float32 run, B a run with rounding points.
# For sequence S of SEQS (lines of N ids, the last T given; the trace holds the prompt's N - T rows and T - 1 steps), a line a block:
#   the residual's size in A (its RMS over the row, mean over rows); the body's output's RMS (the post-norm divides by it); the post-normed output's RMS over
#   the residual's; |x + p| over |x| + |p| (1: no cancellation); and B from A as |difference| / |A| (L2, a row): in h, in o, in p, and in x after the block,
#   the mean over the prompt's rows and over the steps' rows.
# usage: trace.py A B SEQS T S [HIDDEN]
import sys, numpy as np
A, B, seqs, T, S = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
d = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
lines = [l for l in open(seqs).read().split("\n") if l.strip()]
N = len(lines[S].split(",")); P = N - T; R = N - 1
def load(dr, name, per):
    v = np.fromfile("%s/%s.f32" % (dr, name), "<f4")
    seq = v.size // len(lines)
    nb = seq // (R * d)                      # records a row
    v = v[S * seq:(S + 1) * seq]
    return v.reshape(R, nb, d).astype(np.float64)            # [row, record, d]: the check's reference runs a token a call, the prompt's too
def l2(v): return np.sqrt((v * v).sum(-1))
def rms(v): return np.sqrt((v * v).mean(-1))
xa, xb = load(A, "x", 0), load(B, "x", 0)
ha, hb, oa, ob, pa, pb = (load(D, n, 0) for n in "hop" for D in (A, B))
nb = ha.shape[1]
rel = lambda b, a: l2(b - a) / np.maximum(l2(a), 1e-30)
pm = lambda v: (v[:P].mean(), v[P:].mean())
print("block\tkind\tx RMS\to RMS\tp RMS / x RMS\t|x+p| / (|x|+|p|)\th: prompt\tsteps\to: prompt\tsteps\tp: prompt\tsteps\tx after: prompt\tsteps\tx after, the worst row")
for b in range(nb):
    x, p = xa[:, b], pa[:, b]
    kind = "ffn" if b % 2 else "mixer"
    cols = [rms(x).mean(), rms(oa[:, b]).mean(), (rms(p) / rms(x)).mean(), (l2(xa[:, b + 1]) / (l2(x) + l2(p))).mean()]
    e = [pm(rel(hb[:, b], ha[:, b])), pm(rel(ob[:, b], oa[:, b])), pm(rel(pb[:, b], pa[:, b])), pm(rel(xb[:, b + 1], xa[:, b + 1]))]
    w = rel(xb[:, b + 1], xa[:, b + 1])
    print("L%d %s\t%s\t%.3g\t%.3g\t%.3g\t%.3g\t" % (b // 2, kind, kind, *cols) + "\t".join("%.2e\t%.2e" % v for v in e) + "\t%.2e (row %d)" % (w.max(), w.argmax()))
w = rel(xb[:, nb], xa[:, nb])
print("# the residual after the last block, B from A, row by row (the prompt's %d rows, then the steps): " % P + " ".join("%.1e" % v for v in w))
print("# the same after block %d (a third of the depth) and %d: " % (nb // 3, 2 * nb // 3) + " | ".join(" ".join("%.1e" % v for v in rel(xb[:, k], xa[:, k])) for k in (nb // 3, 2 * nb // 3)))
