# The layer check's lines of each row's residual after each layer (kind.sh's output) as a table: a line a layer, the residual's L2 difference from the
# reference's own run over the reference's L2 size, for each position (the prompt's rows, then the steps); before them the mean over the prompt's rows, over
# the steps' rows, and the largest with its position. usage: kindrows.py OUTPUT PROMPT
import sys, re
prompt = int(sys.argv[2]); t = {}
for l in open(sys.argv[1]):
    m = re.match(r"\s+L(\d+) after the layer, position (\d+): \S+ from the reference's own; l2 (\S+) of (\S+), largest (\S+)", l)
    if m: t.setdefault(int(m.group(1)), {})[int(m.group(2))] = float(m.group(3)) / float(m.group(4))
n = max(max(r) for r in t.values()) + 1
print("layer\tprompt rows, mean\tstep rows, mean\tlargest (position)\t" + "\t".join("p%d" % p for p in range(n)))
for l in sorted(t):
    r = [t[l][p] for p in range(n)]
    w = max(range(n), key=lambda p: r[p])
    print("L%d\t%.2e\t%.2e\t%.2e (%d)\t" % (l, sum(r[:prompt]) / prompt, sum(r[prompt:]) / (n - prompt), r[w], w) + "\t".join("%.1e" % v for v in r))
