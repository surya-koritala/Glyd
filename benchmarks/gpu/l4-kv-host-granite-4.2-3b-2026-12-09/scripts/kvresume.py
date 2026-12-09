#!/usr/bin/env python3
"""#569 on a real model: a conversation whose blocks leave the GPU for another and that comes back for its next turn, against a running `glyd-engine serve`.
kvresume.py URL MODEL OUT.json: turn 1 of conversation A (a document of facts and a question), then conversation B (another, longer document) which takes the
GPU's pages, then turn 2 of A (turn 1, its reply, a second question); temperature 0. Writes the replies, each turn's usage and time to the first token, and
/stats' kv_host before and after turn 2."""
import json
import sys
import time
import urllib.request

url, model, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
rivers = ["Alder", "Birch", "Cedar", "Dune", "Ember", "Fjord", "Grove", "Heath", "Isle", "Juniper", "Kelp", "Larch", "Moss", "Nettle", "Oak", "Pine"]


def doc(seed, n):
    lines = []
    for i in range(n):
        r = rivers[(i * 7 + seed) % len(rivers)]
        lines.append(f"Record {seed}-{i}: the {r} river at station {i * 13 % 97} measured {(i * 37 + seed * 11) % 900 + 100} cubic metres a second in year {1900 + (i * 3 + seed) % 120}.")
    return "\n".join(lines)


def post(path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    text = []
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            v = json.loads(line[6:])
            if v.get("usage"):
                usage = v["usage"]
            for ch in v.get("choices", []):
                d = (ch.get("delta", {}).get("reasoning_content") or "") + (ch.get("delta", {}).get("content") or "")
                if d:
                    if first is None:
                        first = time.time() - t0
                    text.append(d)
    return "".join(text), usage, first


def chat(messages):
    return post("/v1/chat/completions", {"model": model, "messages": messages, "temperature": 0, "max_tokens": 96, "stream": True, "stream_options": {"include_usage": True}})


def stats():
    with urllib.request.urlopen(url + "/stats", timeout=30) as r:
        return json.loads(r.read()).get("kv_host")


a1 = [{"role": "user", "content": doc(1, 50) + "\n\nWhich river had the largest flow in these records, and in which year? Answer in one sentence."}]
r1, u1, t1 = chat(a1)
b = [{"role": "user", "content": doc(2, 100) + "\n\nList three stations of the Moss river in these records. Answer in one sentence."}]
rb, ub, tb = chat(b)
before = stats()
a2 = a1 + [{"role": "assistant", "content": r1}, {"role": "user", "content": "And which river had the smallest flow, in which year? Answer in one sentence."}]
r2, u2, t2 = chat(a2)
after = stats()
res = {"turn1": {"reply": r1, "usage": u1, "ttft_s": t1}, "other": {"reply": rb, "usage": ub, "ttft_s": tb}, "turn2": {"reply": r2, "usage": u2, "ttft_s": t2},
       "kv_host_before": before, "kv_host_after": after}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: (v if k.startswith("kv") else {"reply": v["reply"][:80], "usage": v["usage"], "ttft_s": v["ttft_s"]}) for k, v in res.items()}, indent=1))
