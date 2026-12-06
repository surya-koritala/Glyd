#!/usr/bin/env python3
"""Reads the sessions' files (TAG.tsv of load.py, run-TAG.log of session.sh) and prints one line a configuration: the figures of the record's table.

usage: summarize.py DIR > results.tsv

A configuration is the tag without its -uN or -loadN ending. Every figure is the median of the measured runs (5) with the smallest and the largest:
  one user: seconds to the first token and tokens a second after it ((made - 1) / (last chunk - first chunk)) at the 100-token and the 6,000-token
  prompt; the long prompt's tokens a second (6,000 / its seconds to the first token);
  4 and 16 users: all users' tokens after their first over the span from the earliest first token to the last token, a round; and the 50th and
  95th percentile of the seconds to the first token over all requests of the 5 rounds (20 and 80 requests; linear interpolation between ranks);
  load: seconds from the start of the container to the end of a first request of one token, the three warm starts; MiB of the card in use with the
  model loaded (as nvidia-smi gives it; 306 MiB were in use with nothing loaded) at 1, 4 and 16 users.
`load1` is the largest one-minute load average written around the session's requests (CI's CPU jobs share the machine).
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


def log(tag):
    p = f"{d}/run-{tag}.log"
    return open(p).read() if os.path.exists(p) else ""


def first_s(tag):
    m = re.search(r"first request of one token ([0-9.]+) \(http 200\)", log(tag))
    return float(m.group(1)) if m else None


def mem(tag):
    m = re.search(r"gpu with the model loaded: (\d+) MiB", log(tag))
    return m.group(1) if m else "-"


def load1(tag):
    v = [float(x) for x in re.findall(r"(?:before the requests|after the requests):.* load ([0-9.]+) ", log(tag))]
    return max(v) if v else None


tags = sorted({re.sub(r"-(u\d+|load\d+)$", "", os.path.basename(p)[4:-4]) for p in glob.glob(d + "/run-*.log")})
cols = ["config", "short_ttft_s", "short_decode_tps", "long_ttft_s", "long_prompt_tps", "long_decode_tps", "x4_total_tps", "x4_ttft_p50_s", "x4_ttft_p95_s",
        "x16_total_tps", "x16_ttft_p50_s", "x16_ttft_p95_s", "load_s_warm_starts", "mib_u1", "mib_u4", "mib_u16", "load1_u1", "load1_u4", "load1_u16", "notes"]
print("\t".join(cols))
for t in tags:
    o, notes = {"config": t}, []
    r1 = rows(f"{d}/{t}-u1.tsv")
    for kind, n in (("short", 100), ("long", 6000)):
        rs = [r for r in r1 if r["phase"] == kind]
        bad = [r for r in rs if r["http"] != "200" or r["made"] != "128" or r["prompt_tokens"] != str(n)]
        if bad:
            notes.append(f"{kind}: {len(bad)} of {len(rs)} requests failed or had other token counts")
        ok = [r for r in rs if r not in bad]
        tt = [float(r["first_token_s"]) for r in ok]
        tps = [(int(r["made"]) - 1) / (float(r["last_at_s"]) - float(r["first_at_s"])) for r in ok]
        o[f"{kind}_ttft_s"], o[f"{kind}_decode_tps"] = mmm(tt), mmm(tps)
        if kind == "long":
            o["long_prompt_tps"] = mmm([n / x for x in tt], "%.0f")
    for n in (4, 16):
        rs = [r for r in rows(f"{d}/{t}-u{n}.tsv") if r["phase"] == f"x{n}"]
        bad = [r for r in rs if r["http"] != "200" or r["made"] != "256" or r["prompt_tokens"] != "100"]
        if bad:
            notes.append(f"x{n}: {len(bad)} of {len(rs)} requests failed or had other token counts")
        if not rs or bad:
            continue
        tot = []
        for k in sorted({r["round"] for r in rs}):
            rr = [r for r in rs if r["round"] == k]
            tot.append(sum(int(r["made"]) - 1 for r in rr) / (max(float(r["last_at_s"]) for r in rr) - min(float(r["first_at_s"]) for r in rr)))
        tt = [float(r["first_token_s"]) for r in rs]
        o[f"x{n}_total_tps"], o[f"x{n}_ttft_p50_s"], o[f"x{n}_ttft_p95_s"] = mmm(tot, "%.1f"), "%.4g" % pct(tt, 0.5), "%.4g" % pct(tt, 0.95)
    starts = [first_s(f"{t}-load{i}") for i in (1, 2, 3)]
    if not any(starts):  # vLLM: its three measured sessions are the same server; the first compiles, so it is listed first and apart
        starts = [first_s(f"{t}-u{n}") for n in (1, 4, 16)]
        o["load_s_warm_starts"] = " ".join("-" if s is None else "%.1f" % s for s in starts) + " (u1 u4 u16 starts)"
    else:
        o["load_s_warm_starts"] = " ".join("-" if s is None else "%.1f" % s for s in starts) + (" (first start %.1f)" % first_s(f"{t}-u1") if first_s(f"{t}-u1") else "")
    for n in (1, 4, 16):
        o[f"mib_u{n}"] = mem(f"{t}-u{n}")
        l = load1(f"{t}-u{n}")
        o[f"load1_u{n}"] = "-" if l is None else "%.1f" % l
        if "did not come up" in log(f"{t}-u{n}"):
            notes.append(f"u{n}: the server did not come up")
    o["notes"] = "; ".join(notes)
    print("\t".join(o.get(c, "-") for c in cols))
