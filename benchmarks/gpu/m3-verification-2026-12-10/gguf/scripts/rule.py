#!/usr/bin/env python3
"""The proposed tolerance for Glyd on a quantized GGUF file, applied to the runs of one file (ask.sh / ask_llama.sh output in OUT):
  Q = llama.cpp on the quantized file (llama-NAME), R = llama.cpp on its own F32 rewrite of that file (llama-f32-NAME: the same decoded weights
  computed in floats), G = Glyd on the quantized file (glyd-NAME). S, llama.cpp's own spread on the file, is R against Q.
  The bounds, all taken from S of the same file, same prompts, same machine (nothing is a constant chosen for Glyd):
    1. G feeds Q's prompt ids on every prompt.
    2. G is no farther from R than Q is: mean and 99th percentile of the absolute log-probability differences, G against R <= Q against R.
    3. G against Q: mean and 99th percentile <= twice S's (G within S of R and Q at S from R put G within 2 S of Q).
    4. Every place where G's likeliest token is not Q's is a near tie: Q's log-probability of its own choice less its log-probability of G's choice is
       at most S's 99th percentile. (A choice Q does not list among its five is not a near tie.)
  The largest difference is reported and not bounded: it falls on tokens far down a row and moves from run to run of one engine.
Places and differences are counted as stats.sh counts them: at every place both runs reached with the same tokens before it, up to and including the
first place they make differently; a difference for each token both list there.
usage: rule.py OUT NAME..."""
import json, sys


def load(path):
    return {d["id"]: d for d in (json.loads(l) for l in open(path) if l.strip())}


def pair(out, a, b):
    ai, bi = load("%s/%s.ids.jsonl" % (out, a)), load("%s/%s.ids.jsonl" % (out, b))
    ag, bg = load("%s/%s.gen.jsonl" % (out, a)), load("%s/%s.gen.jsonl" % (out, b))
    r = {"ids": 0, "prompts": 0, "all": 0, "places": 0, "best": 0, "ds": [], "misses": []}
    for pid, x in ag.items():
        y = bg[pid]
        r["prompts"] += 1
        if ai[pid]["prompt_ids"] != bi[pid]["prompt_ids"]:
            continue
        r["ids"] += 1
        m = min(len(x["ids"]), len(y["ids"]))
        d = next((i for i in range(m) if x["ids"][i] != y["ids"][i]), None)
        if d is None and len(x["ids"]) == len(y["ids"]):
            r["all"] += 1
        n = m if d is None else d + 1
        r["places"] += n
        for i in range(n):
            xa, yb = x["top"][i], y["top"][i]
            lb = {t: lp for t, lp in yb}
            r["ds"] += [abs(lp - lb[t]) for t, lp in xa if t in lb]
            if xa[0][0] == yb[0][0]:
                r["best"] += 1
                continue
            la = {t: lp for t, lp in xa}
            gap_a = xa[0][1] - la[yb[0][0]] if yb[0][0] in la else None
            gap_b = yb[0][1] - lb[xa[0][0]] if xa[0][0] in lb else None
            r["misses"].append((pid, i, gap_a, gap_b))
    s = sorted(r["ds"])
    c = len(s)
    r.update(n=c, mean=sum(s) / c, median=s[c // 2], p99=s[int(c * 0.99)], max=s[-1])
    return r


def line(name, r):
    return "%-34s %d/%d  %d/%d  %d/%d  %5d  %.4f  %.4f  %.4f  %.4f" % (name, r["ids"], r["prompts"], r["all"], r["ids"], r["best"], r["places"],
                                                                     r["n"], r["mean"], r["median"], r["p99"], r["max"])


def ok(b):
    return "holds" if b else "FAILS"


out = sys.argv[1]
for name in sys.argv[2:]:
    q, rr, g = "llama-" + name, "llama-f32-" + name, "glyd-" + name
    S, GR, GQ = pair(out, rr, q), pair(out, rr, g), pair(out, q, g)
    print("## %s" % name)
    print("%-34s %s" % ("A against B", "prompt ids same | all made tokens same | likeliest same / places | differences | mean | median | 99th percentile | largest"))
    print(line("S: llama.cpp F32 against quantized", S))
    print(line("Glyd against llama.cpp F32", GR))
    print(line("Glyd against llama.cpp quantized", GQ))
    print("1. prompt ids the same on every prompt: %d of %d: %s" % (GQ["ids"], GQ["prompts"], ok(GQ["ids"] == GQ["prompts"])))
    print("2. Glyd against F32 no farther than llama.cpp: mean %.4f <= %.4f: %s; 99th percentile %.4f <= %.4f: %s"
          % (GR["mean"], S["mean"], ok(GR["mean"] <= S["mean"]), GR["p99"], S["p99"], ok(GR["p99"] <= S["p99"])))
    print("3. Glyd against llama.cpp on the file within twice S: mean %.4f <= %.4f: %s; 99th percentile %.4f <= %.4f: %s"
          % (GQ["mean"], 2 * S["mean"], ok(GQ["mean"] <= 2 * S["mean"]), GQ["p99"], 2 * S["p99"], ok(GQ["p99"] <= 2 * S["p99"])))
    ties = [m[2] is not None and m[2] <= S["p99"] for m in GQ["misses"]]
    print("4. every miss a near tie (llama.cpp's gap between its choice and Glyd's <= %.4f): %d of %d: %s"
          % (S["p99"], sum(ties), len(ties), ok(all(ties))))
    for (pid, i, ga, gb), t in zip(GQ["misses"], ties):
        print("   %s place %d: llama.cpp's gap %s, Glyd's gap %s" % (pid, i, "not listed" if ga is None else "%.4f" % ga, "not listed" if gb is None else "%.4f" % gb))
    for (pid, i, ga, gb) in S["misses"]:
        print("   (S's own miss: %s place %d: F32 run's gap %s, quantized run's gap %s)" % (pid, i, "not listed" if ga is None else "%.4f" % ga, "not listed" if gb is None else "%.4f" % gb))
    print()
