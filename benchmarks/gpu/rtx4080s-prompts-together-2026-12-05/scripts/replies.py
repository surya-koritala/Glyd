#!/usr/bin/env python3
"""The replies themselves: 16 of the short prompts, 64 new tokens each, greedy; one after another (USERS 1) or all begun at the same moment.

usage: replies.py URL MODEL ENGINE PROMPTS.json USERS OUT.tsv        (session.sh's client, CLIENT=replies.py)
       replies.py compare A.tsv B.tsv                                how many of the 16 replies are the same text, and where the others part

The prompts are the 16 before the file's last one (the measured rounds of load.py and mixed.py never reach them at the counts this record ran).
OUT.tsv, a line a prompt: its place, the completion tokens the server counted, the reply's text as JSON.
"""
import http.client, json, sys, threading, urllib.parse

if sys.argv[1] == "compare":
    a, b = ([l.split("\t") for l in open(p).read().splitlines()] for p in sys.argv[2:4])
    same, parts = 0, []
    for x, y in zip(a, b):
        tx, ty = json.loads(x[2]), json.loads(y[2])
        if tx == ty:
            same += 1
        else:
            parts.append("%s at character %d of %d" % (x[0], next((i for i, (p, q) in enumerate(zip(tx, ty)) if p != q), min(len(tx), len(ty))), len(tx)))
    print("%s against %s: %d of %d replies the same%s" % (sys.argv[2].split("/")[-1], sys.argv[3].split("/")[-1], same, len(a), "; the others part: prompt " + ", ".join(parts) if parts else ""))
    sys.exit(0)

URL, MODEL, ENGINE, PROMPTS, USERS, OUT = sys.argv[1:7]
u = urllib.parse.urlparse(URL)
prompts = json.load(open(PROMPTS))["short"][-17:-1]
pen = {"llama": "repeat_penalty"}.get(ENGINE, "repetition_penalty")
res = [None] * len(prompts)


def ask(i, start):
    body = json.dumps({"model": MODEL, "prompt": prompts[i], "max_tokens": 64, "temperature": 0, "seed": 0, pen: 1.0, "ignore_eos": True})
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    c.connect()
    start.wait()
    c.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
    d = json.loads(c.getresponse().read())
    res[i] = (d["usage"]["completion_tokens"], d["choices"][0]["text"])
    c.close()


go = threading.Event()
if int(USERS) == 1:
    go.set()
    for i in range(len(prompts)):
        ask(i, go)
else:
    ts = [threading.Thread(target=ask, args=(i, go)) for i in range(len(prompts))]
    for t in ts:
        t.start()
    import time
    time.sleep(0.2)
    go.set()
    for t in ts:
        t.join()
with open(OUT, "w") as f:
    for i, (n, text) in enumerate(res):
        f.write("%d\t%d\t%s\n" % (i, n, json.dumps(text)))
