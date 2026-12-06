#!/usr/bin/env python3
"""The client of this record (the speed table's, with 2,000-token prompts added for one user): streamed greedy completions of prompts given as token ids, one user or N at once.

usage: load.py URL MODEL ENGINE PROMPTS.json USERS OUT.tsv

ENGINE is glyd, vllm or llama (only the name of the field that turns the repetition penalty off differs).
PROMPTS.json: {"short": [[ids], ...], "long": [[ids], ...], "mid": [[ids], ...]}, every prompt different from its first token on; none is sent twice to one server.
USERS 1: a warm-up of one short, one long and one 2,000-token prompt, then RUNS short prompts, RUNS long prompts and RUNS 2,000-token prompts
("mid") one after another, NEW1 new tokens each.
USERS N: a warm-up round, then ROUNDS rounds of N short prompts begun at the same moment, NEWN new tokens each.
Each request: temperature 0, seed 0, the repetition penalty 1, ignore_eos (so every engine makes the same count of tokens), streamed with the usage.
A line a request: phase, round, user, the prompt's ids, the server's prompt and completion token counts, the chunks that carried a choice,
seconds from the request's first byte sent to the first such chunk, seconds from the round's start to the first and to the last such chunk, HTTP status.
Only the standard library; times are the client's, on the server's machine.
"""
import http.client, json, sys, threading, time, urllib.parse

URL, MODEL, ENGINE, PROMPTS, USERS, OUT = sys.argv[1:7]
USERS = int(USERS)
RUNS, ROUNDS, NEW1, NEWN = 5, 5, 128, 256
u = urllib.parse.urlparse(URL)
prompts = json.load(open(PROMPTS))
pen = {"llama": "repeat_penalty"}.get(ENGINE, "repetition_penalty")


def ask(ids, new, start, t_round, res):
    body = json.dumps({"model": MODEL, "prompt": ids, "max_tokens": new, "temperature": 0, "seed": 0, pen: 1.0, "ignore_eos": True,
                       "stream": True, "stream_options": {"include_usage": True}})
    r = {"ids": len(ids), "pt": "-", "ct": "-", "chunks": 0, "ttft": "-", "first": "-", "last": "-", "http": "-", "timings": None}
    res.append(r)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
        c.connect()
        start.wait()
        t0 = time.perf_counter()
        c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        resp = c.getresponse()
        r["http"] = resp.status
        first = last = None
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
            if d.get("timings"):
                r["timings"] = d["timings"]
            if d.get("choices"):
                r["chunks"] += 1
                if first is None:
                    first = now
                last = now
        c.close()
        if first is not None:
            r["ttft"], r["first"], r["last"] = first - t0, first - t_round[0], last - t_round[0]
    except Exception as e:  # a failed request is a line of the result, not a stop
        r["http"] = "error: " + str(e)[:80].replace("\t", " ")


def round_of(batch, new):
    res, start, t_round = [], threading.Event(), [0.0]
    ts = [threading.Thread(target=ask, args=(ids, new, start, t_round, res)) for ids in batch]
    for t in ts:
        t.start()
    time.sleep(0.2)  # every connection is open before the round begins
    t_round[0] = time.perf_counter()
    start.set()
    for t in ts:
        t.join()
    return res


out = open(OUT, "w")
out.write("phase\tround\tuser\tprompt_ids\tprompt_tokens\tmade\tchunks\tfirst_token_s\tfirst_at_s\tlast_at_s\thttp\n")
side = open(OUT.replace(".tsv", ".timings.jsonl"), "w")


def put(phase, rnd, res):
    for i, r in enumerate(res):
        f = lambda x: "%.5f" % x if isinstance(x, float) else str(x)
        out.write("\t".join([phase, str(rnd), str(i), str(r["ids"]), str(r["pt"]), str(r["ct"]), str(r["chunks"]), f(r["ttft"]), f(r["first"]), f(r["last"]), str(r["http"])]) + "\n")
        if r["timings"]:
            side.write(json.dumps({"phase": phase, "round": rnd, "user": i, "timings": r["timings"]}) + "\n")
    out.flush()


short, long_, mid = iter(prompts["short"]), iter(prompts["long"]), iter(prompts["mid"])
if USERS == 1:
    put("warm-short", 0, round_of([next(short)], NEW1))
    put("warm-long", 0, round_of([next(long_)], NEW1))
    put("warm-mid", 0, round_of([next(mid)], NEW1))
    for i in range(RUNS):
        put("short", i + 1, round_of([next(short)], NEW1))
    for i in range(RUNS):
        put("long", i + 1, round_of([next(long_)], NEW1))
    for i in range(RUNS):
        put("mid", i + 1, round_of([next(mid)], NEW1))
else:
    put("warm-x%d" % USERS, 0, round_of([next(short) for _ in range(USERS)], NEWN))
    for i in range(ROUNDS):
        put("x%d" % USERS, i + 1, round_of([next(short) for _ in range(USERS)], NEWN))
