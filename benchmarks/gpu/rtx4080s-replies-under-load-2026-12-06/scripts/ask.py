#!/usr/bin/env python3
"""Replies with each step's log-probabilities: 16 short prompts, 64 new tokens each, greedy, the repetition penalty off.

usage: ask.py URL MODEL ENGINE PROMPTS.json USERS OUT.tsv        (session.sh's client, CLIENT=ask.py)

What is asked is in the environment, so that one server answers several ways one after another:
  ASKS    a list of WAY[:GROUP][:LP], comma separated, run in order. WAY: alone (one request after another), together (all begun at the same
          moment, a connection each), list (one request whose prompt is the list of all of them), spread (a request begun every SPREAD_MS).
          GROUP: which 16 of the short prompts (0: the 16 before the file's last one, g: the 16 before those of g - 1). LP: how many
          likeliest tokens a step's log-probabilities list (0: none asked).
  ORDER   for list: a file of an earlier together ask; the list is sent in the order the server numbered that ask's requests.
  PLACE   for list: the first prompt is sent as the list's PLACE-th (from 0), the others in their order.
  OTHERS  a group: every prompt but the first is that group's instead (the same lengths, other content).
  NEW     new tokens a reply (64). COUNT: only the first COUNT prompts of a group (16).
Writes OUT.tsv's directory/NAME.json for each ask (NAME = TAG-WAY-GROUP-LP-N, N the ask's place in ASKS): a list, a prompt each, of
{text, tokens, lps, top, id} (tokens as the server's log-probabilities name them; top a list of {token: logprob} a step).
"""
import http.client, json, os, sys, threading, time, urllib.parse

URL, MODEL, ENGINE, PROMPTS, USERS, OUT = sys.argv[1:7]
u = urllib.parse.urlparse(URL)
short = json.load(open(PROMPTS))["short"]
NEW = int(os.environ.get("NEW", "64"))
pen = {"llama": "repeat_penalty"}.get(ENGINE, "repetition_penalty")


def body(prompt, lp):
    b = {"model": MODEL, "prompt": prompt, "max_tokens": NEW, "temperature": 0, "seed": 0, pen: 1.0, "ignore_eos": True}
    if lp:
        b["logprobs"] = lp
    return json.dumps(b)


def choice(c, rid=None):
    l = c.get("logprobs") or {}
    return {"text": c["text"], "tokens": l.get("tokens"), "lps": l.get("token_logprobs"), "top": l.get("top_logprobs"), "id": rid}


def first(d):
    return choice(d["choices"][0], d.get("id"))


def post(b, start=None):
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    c.connect()
    if start is not None:
        start.wait()
    c.request("POST", "/v1/completions", b, {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    c.close()
    return d


def run(way, prompts, lp):
    res = [None] * len(prompts)
    if way == "alone":
        for i, p in enumerate(prompts):
            res[i] = first(post(body(p, lp)))
    elif way == "list":
        # (ORDER: a file of an earlier ask whose requests' ids give the order the server took them in; the list is sent in that order)
        order = list(range(len(prompts)))
        if os.environ.get("ORDER"):
            ids = [int(x["id"].split("-")[-1]) for x in json.load(open(os.environ["ORDER"]))]
            order = sorted(order, key=lambda i: ids[i])
            # (SWAP=a,b: the a-th and b-th of that order the other way round, where the server took two requests in another order than it numbered them)
            if os.environ.get("SWAP"):
                a, b = (int(v) for v in os.environ["SWAP"].split(","))
                order[a], order[b] = order[b], order[a]
        # (PLACE=k: the first prompt sent as the list's k-th, counted from 0, the others in their order)
        if os.environ.get("PLACE"):
            order = order[1:]
            order.insert(int(os.environ["PLACE"]), 0)
        d = post(body([prompts[i] for i in order], lp))
        for c in d["choices"]:
            res[order[c["index"]]] = choice(c, "%s:%d" % (d.get("id"), c["index"]))
    else:
        go = threading.Event()
        gap = float(os.environ.get("SPREAD_MS", "20")) / 1e3 if way == "spread" else 0.0

        def ask(i):
            go.wait()
            if gap:
                time.sleep(gap * i)
            res[i] = first(post(body(prompts[i], lp)))

        ts = [threading.Thread(target=ask, args=(i,)) for i in range(len(prompts))]
        for t in ts:
            t.start()
        time.sleep(0.2)
        go.set()
        for t in ts:
            t.join()
    return res


tag = os.path.basename(OUT)[:-4]
for n, a in enumerate(os.environ.get("ASKS", "alone:0:5").split(",")):
    f = a.split(":")
    way, g, lp = f[0], int(f[1]) if len(f) > 1 else 0, int(f[2]) if len(f) > 2 else 5
    prompts = short[len(short) - 17 - 16 * g:len(short) - 1 - 16 * g][:int(os.environ.get("COUNT", "16"))]
    # (OTHERS=h: every prompt but the first from group h instead, each of the same length: the first prompt beside other content)
    if os.environ.get("OTHERS"):
        h = int(os.environ["OTHERS"])
        prompts = prompts[:1] + short[len(short) - 17 - 16 * h:len(short) - 1 - 16 * h][1:len(prompts)]
    t = time.time()
    res = run(way, prompts, lp)
    json.dump(res, open("%s/%s-%s-%d-%d-%d.json" % (os.path.dirname(OUT), tag, way, g, lp, n), "w"))
    print("%s %s group %d lp %d: %.1f s" % (tag, way, g, lp, time.time() - t), flush=True)
    time.sleep(0.5)
open(OUT, "w").write("done\n")
