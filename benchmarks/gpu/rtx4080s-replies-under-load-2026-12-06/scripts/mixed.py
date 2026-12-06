#!/usr/bin/env python3
"""Prompts that arrive while others decode: half of USERS begin together and decode; AT seconds later the other half's prompts arrive together.

usage: mixed.py URL MODEL ENGINE PROMPTS.json USERS OUT.tsv

The requests are load.py's (token ids, temperature 0, seed 0, the repetition penalty 1, ignore_eos, streamed): the first half NEW_A new tokens each,
the second half NEW_B. A warm-up round, then ROUNDS rounds; no prompt is sent twice.
OUT.tsv, a line a request: round, group (decoding or arriving), user, the server's prompt and completion token counts, seconds from the request's
first byte to its first token, seconds from the round's start to its first and last token, HTTP status.
OUT.mixed.tsv, a line a round, of the users that were decoding, with t the moment the second half was sent:
  tokens a second a user in the WINDOW before t, in the WINDOW after t, and in the WINDOW after that (their tokens received in it over its length
  and their count); the longest wait between two tokens of one user that ends after t and begins before t + WINDOW; and the arriving users' seconds
  to their first token, the smallest, the median and the largest.
Only the standard library; times are the client's, on the server's machine.
"""
import http.client, json, statistics, sys, threading, time, urllib.parse

URL, MODEL, ENGINE, PROMPTS, USERS, OUT = sys.argv[1:7]
HALF = int(USERS) // 2
ROUNDS, NEW_A, NEW_B, AT, WINDOW = 5, 512, 128, 1.0, 0.25
u = urllib.parse.urlparse(URL)
prompts = json.load(open(PROMPTS))
pen = {"llama": "repeat_penalty"}.get(ENGINE, "repetition_penalty")


def ask(ids, new, start, res):
    body = json.dumps({"model": MODEL, "prompt": ids, "max_tokens": new, "temperature": 0, "seed": 0, pen: 1.0, "ignore_eos": True,
                       "stream": True, "stream_options": {"include_usage": True}})
    r = {"pt": "-", "ct": "-", "t0": None, "at": [], "http": "-"}
    res.append(r)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
        c.connect()
        start.wait()
        r["t0"] = time.perf_counter()
        c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        resp = c.getresponse()
        r["http"] = resp.status
        while True:
            line = resp.readline()
            if not line:
                break
            now = time.perf_counter()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]" or not data:
                continue
            d = json.loads(data)
            if d.get("usage"):
                r["pt"], r["ct"] = d["usage"].get("prompt_tokens", "-"), d["usage"].get("completion_tokens", "-")
            if d.get("choices"):
                r["at"].append(now)
        c.close()
    except Exception as e:  # a failed request is a line of the result, not a stop
        r["http"] = "error: " + str(e)[:80].replace("\t", " ")


def round_of(first, second):
    a, b, go_a, go_b = [], [], threading.Event(), threading.Event()
    ts = [threading.Thread(target=ask, args=(ids, NEW_A, go_a, a)) for ids in first] + [threading.Thread(target=ask, args=(ids, NEW_B, go_b, b)) for ids in second]
    for t in ts:
        t.start()
    time.sleep(0.2)  # every connection is open before the round begins
    t_round = time.perf_counter()
    go_a.set()
    time.sleep(max(0.0, t_round + AT - time.perf_counter()))
    t_b = time.perf_counter()
    go_b.set()
    for t in ts:
        t.join()
    return t_round, t_b, a, b


out = open(OUT, "w")
out.write("round\tgroup\tuser\tprompt_tokens\tmade\tfirst_token_s\tfirst_at_s\tlast_at_s\thttp\n")
mixed = open(OUT.replace(".tsv", ".mixed.tsv"), "w")
mixed.write("round\tdecoding_tps_a_user_before\tduring\tafter\tlongest_wait_ms\tarriving_first_token_ms_min\tmedian\tmax\n")
short = iter(prompts["short"])
for rnd in range(ROUNDS + 1):
    t_round, t_b, a, b = round_of([next(short) for _ in range(HALF)], [next(short) for _ in range(HALF)])
    for group, rs in (("decoding", a), ("arriving", b)):
        for i, r in enumerate(rs):
            f = lambda x: "%.5f" % x
            t = r["at"]
            out.write("\t".join([str(rnd), group, str(i), str(r["pt"]), str(r["ct"])] + ([f(t[0] - r["t0"]), f(t[0] - t_round), f(t[-1] - t_round)] if t else ["-"] * 3) + [str(r["http"])]) + "\n")
    out.flush()
    if rnd == 0 or not all(r["at"] for r in a + b):
        continue
    rate = lambda lo, hi: sum(1 for r in a for x in r["at"] if lo < x <= hi) / (hi - lo) / len(a)
    wait = max((y - x for r in a for x, y in zip(r["at"], r["at"][1:]) if y > t_b and x < t_b + WINDOW), default=0.0)
    first = [r["at"][0] - r["t0"] for r in b]
    mixed.write("%d\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\t%.1f\n" % (rnd, rate(t_b - WINDOW, t_b), rate(t_b, t_b + WINDOW), rate(t_b + WINDOW, t_b + 2 * WINDOW), wait * 1e3,
                                                                  min(first) * 1e3, statistics.median(first) * 1e3, max(first) * 1e3))
    mixed.flush()
