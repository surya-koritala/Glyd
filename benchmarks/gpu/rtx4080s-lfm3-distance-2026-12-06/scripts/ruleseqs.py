# The release check's own sequences of a run that wrote its reference's rows: each prompt by the check's rule (the k-th of (P (k + 1) / USERS) tokens, the
# i-th 3 + (7919 i + 104729 k) mod (VOCAB - 3)), then the reference's likeliest token of each of its T rows. usage: ruleseqs.py DIR USERS T P VOCAB OUT
import sys, numpy as np
d, users, T, P, vocab, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
lines = []
for k in range(users):
    n = max(1, P * (k + 1) // users)
    prompt = [3 + (i * 7919 + k * 104729) % (vocab - 3) for i in range(n)]
    rows = np.fromfile("%s/ref-%d.f32" % (d, k), "<f4").reshape(T, -1)
    lines.append(",".join(map(str, prompt + [int(r.argmax()) for r in rows])))
open(out, "w").write("\n".join(lines) + "\n")
print(len(lines), "sequences of", ", ".join(str(len(l.split(","))) for l in lines), "tokens")
