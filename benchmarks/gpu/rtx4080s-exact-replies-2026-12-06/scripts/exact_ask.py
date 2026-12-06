#!/usr/bin/env python3
"""Replies with each step's log-probabilities, for the record of exact replies: groups of 16 prompts of 10 to 6,000 tokens, 64 new tokens each.

usage: exact_ask.py URL MODEL ENGINE PROMPTS.json USERS OUT.tsv        (session.sh's client, CLIENT=exact_ask.py)

What is asked is in the environment, so that one server answers several ways one after another:
  ASKS   a list of WAY:GROUP:DRAW:TURN, comma separated, run in order.
         WAY: alone (one request after another), together (all begun at the same moment, a connection each), spread (a request begun every
         SPREAD_MS, 20 by default), mixed (the 8 odd prompts begun once the 8 even ones have their first token: prompts arrive while others decode).
         GROUP: which 16 prompts. DRAW: g (greedy) or s (temperature 0.8, a seed a prompt).
         TURN: 1, or 2: each prompt followed by its own first reply (read from REF, a directory of an earlier server's turn-1 files of the
         same group and draw asked alone) and 30 tokens more: a conversation's next turn.
  NEW    new tokens a reply (64). COUNT: only the first COUNT prompts of a group (16).
The server names tokens by id (--return-tokens-as-token-ids). Writes OUT.tsv's directory/TAG-N-WAY-GROUP-DRAW-TURN.json for each ask (N its
place in ASKS): a list, a prompt each, of {ids, lps, top, usage, id}.
"""
import http.client, json, os, sys, threading, time, urllib.parse

URL, MODEL, ENGINE, PROMPTS, USERS, OUT = sys.argv[1:7]
u = urllib.parse.urlparse(URL)
src = json.load(open(PROMPTS))
NEW = int(os.environ.get("NEW", "64"))
LENS = [10, 23, 50, 100, 100, 150, 250, 400, 600, 900, 1300, 1800, 2500, 3500, 4800, 6000]
head = []
for a, b in zip(src["long"][0], src["long"][1]):
    if a != b or len(head) >= 4:
        break
    head.append(a)
pool = [p[len(head):] for p in src["long"]]


def prompt(g, i):
    n = LENS[i] - len(head)
    body = pool[(5 * g + i) % len(pool)]
    off = (131 * (16 * g + i)) % max(1, len(body) - n)
    return head + body[off:off + n]


def more(g, i):
    body = pool[(5 * g + i + 3) % len(pool)]
    off = (977 * (16 * g + i) + 11) % (len(body) - 30)
    return body[off:off + 30]


def body(p, draw, i, g):
    b = {"model": MODEL, "prompt": p, "max_tokens": NEW, "repetition_penalty": 1.0, "ignore_eos": True, "logprobs": 5}
    b.update({"temperature": 0.8, "seed": 1000 + 16 * g + i} if draw == "s" else {"temperature": 0, "seed": 0})
    return json.dumps(b)


def tid(t):
    return int(t.split(":")[1])


def first(d):
    if "choices" not in d:
        return {"error": d}
    c = d["choices"][0]
    l = c.get("logprobs") or {}
    return {"ids": [tid(t) for t in l.get("tokens") or []], "lps": l.get("token_logprobs"), "top": l.get("top_logprobs"), "usage": d.get("usage"), "id": d.get("id")}


def post(b, start=None, seen=None):
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=1800)
    c.connect()
    if start is not None:
        start.wait()
    if seen is None:
        c.request("POST", "/v1/completions", b, {"Content-Type": "application/json"})
        d = json.loads(c.getresponse().read())
        c.close()
        return d
    # (streamed, to say when the first token came: the events' pieces put back together as the whole reply is)
    c.request("POST", "/v1/completions", json.dumps(dict(json.loads(b), stream=True, stream_options={"include_usage": True})), {"Content-Type": "application/json"})
    r = c.getresponse()
    out = {"choices": [{"text": "", "logprobs": {"tokens": [], "token_logprobs": [], "top_logprobs": []}}]}
    for line in r:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        e = json.loads(line[6:])
        out["id"] = e.get("id", out.get("id"))
        if e.get("usage"):
            out["usage"] = e["usage"]
        for ch in e.get("choices") or []:
            l = ch.get("logprobs") or {}
            if l.get("tokens"):
                seen.set()
            for k in ("tokens", "token_logprobs", "top_logprobs"):
                out["choices"][0]["logprobs"][k] += l.get(k) or []
    c.close()
    return out


def run(way, prompts, draw, g):
    res = [None] * len(prompts)
    if way == "alone":
        for i, p in enumerate(prompts):
            res[i] = first(post(body(p, draw, i, g)))
        return res
    go = threading.Event()
    gap = float(os.environ.get("SPREAD_MS", "20")) / 1e3 if way == "spread" else 0.0
    seen = [threading.Event() for _ in prompts]

    def ask(i):
        go.wait()
        if way == "mixed":
            if i % 2:
                # (once every even prompt has its first token: this one arrives while they decode)
                for j in range(0, len(prompts), 2):
                    seen[j].wait()
            res[i] = first(post(body(prompts[i], draw, i, g), None, seen[i]))
            return
        if gap:
            time.sleep(gap * i)
        res[i] = first(post(body(prompts[i], draw, i, g)))

    ts = [threading.Thread(target=ask, args=(i,)) for i in range(len(prompts))]
    for t in ts:
        t.start()
    time.sleep(0.2)
    go.set()
    for t in ts:
        t.join()
    return res


def hits():
    # (the server's count of prompt tokens found in its cache so far: /stats)
    try:
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
        c.request("GET", "/stats")
        d = json.loads(c.getresponse().read())
        c.close()
        return d.get("prefix_hit_tokens") or 0
    except Exception:
        return -1


tag = os.path.basename(OUT)[:-4]
for n, a in enumerate(os.environ.get("ASKS", "alone:0:g:1").split(",")):
    way, g, draw, turn = a.split(":")
    g = int(g)
    count = int(os.environ.get("COUNT", "16"))
    prompts = [prompt(g, i) for i in range(count)]
    if turn == "2":
        ref = json.load(open("%s/%s-%d-%s-1.json" % (os.environ["REF"], "alone", g, draw)))
        prompts = [p + r["ids"] + more(g, i) for i, (p, r) in enumerate(zip(prompts, ref))]
    t, h0 = time.time(), hits()
    res = run(way, prompts, draw, g)
    found = hits() - h0
    json.dump(res, open("%s/%s-%d-%s-%d-%s-%s.json" % (os.path.dirname(OUT), tag, n, way, g, draw, turn), "w"))
    bad = sum(1 for r in res if "error" in r)
    print("%s %s group %d %s turn %s: %.1f s, %d of %d prompt tokens found in the cache%s" % (
        tag, way, g, draw, turn, time.time() - t, found, sum(len(p) for p in prompts),
        ", %d requests failed: %s" % (bad, [r["error"] for r in res if "error" in r][:1]) if bad else ""), flush=True)
    time.sleep(0.5)
open(OUT, "w").write("done\n")
