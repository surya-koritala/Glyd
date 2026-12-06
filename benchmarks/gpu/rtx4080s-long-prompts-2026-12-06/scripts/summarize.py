#!/usr/bin/env python3
"""Reads the sessions' files (TAG.tsv of load.py) and prints one line a configuration: the figures of the record's table.

usage: summarize.py DIR > results.tsv

A configuration is the tag without its -uN ending. Every figure is the median of the measured runs (5) with the smallest and the largest:
  one user: seconds to the first token and tokens a second after it ((made - 1) / (last chunk - first chunk)) at the 100-token ("short"), the
  6,000-token ("long") and the 2,000-token ("mid") prompt; the long and the mid prompt's tokens a second (its tokens / its seconds to the first token);
  16 users: all users' tokens after their first over the span from the earliest first token to the last token, a round; and the 50th and 95th
  percentile of the seconds to the first token over all requests of the 5 rounds (80 requests; linear interpolation between ranks).
The speed table's summarize.py with the 2,000-token prompts added and what this record does not measure (4 users, the load time, the memory) left out.
"""
import glob, os, re, statistics, sys

d = sys.argv[1]


def rows(path):
    if not os.path.exists(path):
        return []
    lines = open(path).read().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, l.split("\t"))) for l in lines[1:]]


def mmm(xs, f="%.4g"):
    if not xs:
        return "-"
    return (f + " (" + f + " to " + f + ")") % (statistics.median(xs), min(xs), max(xs))


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


tags = sorted({re.sub(r"-u\d+$", "", os.path.basename(p)[:-4]) for p in glob.glob(d + "/*-u*.tsv")})
cols = ["config", "short_ttft_s", "short_decode_tps", "long_ttft_s", "long_prompt_tps", "long_decode_tps", "mid_ttft_s", "mid_prompt_tps", "mid_decode_tps",
        "x16_total_tps", "x16_ttft_p50_s", "x16_ttft_p95_s", "notes"]
print("\t".join(cols))
for t in tags:
    o, notes = {"config": t}, []
    r1 = rows(f"{d}/{t}-u1.tsv")
    for kind, n in (("short", 100), ("long", 6000), ("mid", 2000)):
        rs = [r for r in r1 if r["phase"] == kind]
        bad = [r for r in rs if r["http"] != "200" or r["made"] != "128" or r["prompt_tokens"] != str(n)]
        if bad or len(rs) != 5:
            notes.append(f"{kind}: {len(rs)} requests, {len(bad)} failed or had other token counts")
        ok = [r for r in rs if r not in bad]
        tt = [float(r["first_token_s"]) for r in ok]
        tps = [(int(r["made"]) - 1) / (float(r["last_at_s"]) - float(r["first_at_s"])) for r in ok]
        o[f"{kind}_ttft_s"], o[f"{kind}_decode_tps"] = mmm(tt), mmm(tps)
        if kind != "short":
            o[f"{kind}_prompt_tps"] = mmm([n / x for x in tt], "%.0f")
    rs = [r for r in rows(f"{d}/{t}-u16.tsv") if r["phase"] == "x16"]
    bad = [r for r in rs if r["http"] != "200" or r["made"] != "256" or r["prompt_tokens"] != "100"]
    if bad or len(rs) != 80:
        notes.append(f"x16: {len(rs)} requests, {len(bad)} failed or had other token counts")
    if rs and not bad:
        tot = []
        for k in sorted({r["round"] for r in rs}):
            rr = [r for r in rs if r["round"] == k]
            tot.append(sum(int(r["made"]) - 1 for r in rr) / (max(float(r["last_at_s"]) for r in rr) - min(float(r["first_at_s"]) for r in rr)))
        tt = [float(r["first_token_s"]) for r in rs]
        o["x16_total_tps"], o["x16_ttft_p50_s"], o["x16_ttft_p95_s"] = mmm(tot, "%.1f"), "%.4g" % pct(tt, 0.5), "%.4g" % pct(tt, 0.95)
    o["notes"] = "; ".join(notes)
    print("\t".join(o.get(c, "-") for c in cols))
