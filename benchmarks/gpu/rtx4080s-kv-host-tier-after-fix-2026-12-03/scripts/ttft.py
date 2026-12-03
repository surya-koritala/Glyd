#!/usr/bin/env python3
"""Time to first token of a conversation's second turn after its KV blocks left the GPU (#569).

usage: ttft.py URL OUT.jsonl --length 4096 --repeats 3 --others 4 --other-tokens 4400 --tag TAG --seed N

Against a server just started: one request that says how many words make a token; one conversation of two turns with nothing
between them (its blocks stay on the GPU: "kept"); then REPEATS conversations, each a first turn (a document of about LENGTH
tokens and a question), then OTHERS other conversations of about OTHER-TOKENS tokens each, two at a time, then its second turn
(the first turn, its reply, one more question). The time to the first token is from the request's first byte to the first
streamed chunk that carries text. /stats is read before and after each part. Standard library only.
"""
import http.client
import json
import random
import sys
import threading
import time
import urllib.parse


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


URL = urllib.parse.urlparse(sys.argv[1])
OUT = sys.argv[2]
LENGTH = int(arg("--length", "4096"))
REPEATS = int(arg("--repeats", "3"))
OTHERS = int(arg("--others", "4"))
OTHER_TOKENS = int(arg("--other-tokens", "4400"))
TAG = arg("--tag", "")

SYL = ["ba", "ke", "ri", "to", "mu", "sa", "ne", "li", "do", "vu", "pa", "te", "mi", "so", "ru", "ka", "le", "ni", "go", "fu"]


def document(seed, words):
    r = random.Random(seed)
    out = []
    for i in range(words):
        out.append("".join(r.choice(SYL) for _ in range(r.randint(1, 3))))
        if i % 12 == 11:
            out[-1] += "."
    return " ".join(out)


def get(path):
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=60)
    c.request("GET", path)
    body = c.getresponse().read()
    c.close()
    return json.loads(body)


def chat(messages, max_tokens=16):
    """A streamed chat request: (seconds to the first chunk with text, seconds in all, the text, the usage)."""
    body = json.dumps({"model": "m", "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}})
    c = http.client.HTTPConnection(URL.hostname, URL.port, timeout=600)
    t0 = time.perf_counter()
    c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"{r.status}: {r.read()[:400]!r}")
    first, text, usage = None, "", None
    while True:
        line = r.readline()
        if not line:
            break
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        j = json.loads(data)
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices", []):
            d = ch.get("delta", {})
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "") + (d.get("reasoning") or "")
            if piece:
                if first is None:
                    first = time.perf_counter() - t0
                text += d.get("content") or ""
    total = time.perf_counter() - t0
    c.close()
    return first, total, text, usage


def figures(stats):
    """What is kept of /stats: the prompt tokens run and the time of the prompt passes so far, and the host tier's figures."""
    return {k: stats.get(k) for k in ("prompt_tokens", "prefill_ms", "prefill_rounds", "steps", "kv_host")}


# how many words make a token: one request of a 600-word document (also the server's first request, not measured)
_, _, _, u = chat([{"role": "user", "content": document(1, 600) + "\n\nSay OK."}], 4)
PER_WORD = u["prompt_tokens"] / 600.0
print(f"calibration: 600 words are {u['prompt_tokens']} prompt tokens", flush=True)
out = open(OUT, "a")
seed = int(arg("--seed", "1000"))
for rep in range(-1, REPEATS):  # (repeat -1: nothing between the turns, the blocks stay on the GPU)
    seed += 100
    doc = document(seed, int(LENGTH / PER_WORD))
    turn1 = [{"role": "user", "content": doc + "\n\nIn one short sentence, what language is this text in?"}]
    s0 = get("/stats")
    f1, t1, reply, u1 = chat(turn1)
    s1 = get("/stats")
    others = []
    if rep >= 0:
        def one(k):
            d = document(seed + 1 + k, int(OTHER_TOKENS / PER_WORD))
            others.append(chat([{"role": "user", "content": d + "\n\nIn one short sentence, how many sentences are above?"}])[3]["prompt_tokens"])
        for k in range(0, OTHERS, 2):
            ts = [threading.Thread(target=one, args=(k + i,)) for i in range(min(2, OTHERS - k))]
            [t.start() for t in ts]
            [t.join() for t in ts]
    s2 = get("/stats")
    turn2 = turn1 + [{"role": "assistant", "content": reply}, {"role": "user", "content": "Now answer the same question in French."}]
    f2, t2, reply2, u2 = chat(turn2)
    s3 = get("/stats")
    rec = {"tag": TAG, "length": LENGTH, "repeat": rep, "kept_on_gpu": rep < 0, "turn1": {"ttft_s": f1, "total_s": t1, "usage": u1},
           "others_prompt_tokens": others, "turn2": {"ttft_s": f2, "total_s": t2, "usage": u2},
           "stats": {"before": figures(s0), "after_turn1": figures(s1), "after_others": figures(s2), "after_turn2": figures(s3)}}
    out.write(json.dumps(rec) + "\n")
    out.flush()
    cached = (u2.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    h2, h3 = s2.get("kv_host") or {}, s3.get("kv_host") or {}
    ret = h3.get("returned", 0) - h2.get("returned", 0) if h3.get("state") == "on" else None
    print(f"length {LENGTH} repeat {rep}: turn 1 {u1['prompt_tokens']} tokens, first token {f1:.3f} s; turn 2 {u2['prompt_tokens']} tokens, "
          f"{cached} said found in the cache, {s3['prompt_tokens'] - s2['prompt_tokens']} run, first token {f2:.3f} s; blocks copied back {ret}; "
          f"host tier {json.dumps(h3)}", flush=True)
