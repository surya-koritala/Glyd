"""compare.py DIR: the greedy tokens of kestrel and wren for the same request (DIR/{kestrel,wren}-sea.json, logprobs on), compared place by place."""
import json, sys

d = sys.argv[1]


def toks(level):
    v = json.load(open(f"{d}/{level}-sea.json"))["response"]
    c = v["choices"][0]
    lp = (c.get("logprobs") or {}).get("content") or []
    return [(x["token"], x["logprob"], [(t["token"], t["logprob"]) for t in x.get("top_logprobs") or []]) for x in lp], c["message"].get("content")


a, ta = toks("kestrel")
b, tb = toks("wren")
same = 0
for x, y in zip(a, b):
    if x[0] != y[0]:
        break
    same += 1
print(f"kestrel {len(a)} tokens, wren {len(b)} tokens; the same token at the first {same} places")
if same < min(len(a), len(b)):
    x, y = a[same], b[same]
    print(f"first difference at place {same}: kestrel {x[0]!r} ({x[1]:.3f}; its next {x[2][1:]}), wren {y[0]!r} ({y[1]:.3f}; its next {y[2][1:]})")
    print("kestrel's top two there:", x[2], " wren's:", y[2])
diffs = [abs(x[1] - y[1]) for x, y in zip(a[:same], b[:same])]
if diffs:
    print(f"over the {same} shared places: largest log-probability difference of the chosen token {max(diffs):.3f} nat, mean {sum(diffs) / len(diffs):.4f}")
print("kestrel:", repr(ta))
print("wren:   ", repr(tb))
