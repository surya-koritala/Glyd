#!/usr/bin/env python3
"""longask.py URL MODEL TOKENS N: N chat requests at once, each a prompt of about TOKENS tokens (a numbered text, different in each), 16 new tokens,
temperature 0; prints each one prompt tokens and seconds."""
import json, sys, threading, time, urllib.request
url, model, tokens, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def body(k):
    words = []
    i = 0
    while len(words) < int(tokens * 0.62):
        words += f"Line {i} of request {k}: the river runs past the old mill and the bell rings at noon.".split()
        i += 1
    return {"model": model, "messages": [{"role": "user", "content": " ".join(words) + "\nHow many lines are there? Answer with a number."}],
            "temperature": 0, "max_tokens": 16}
out = [None] * n
def go(k):
    t = time.time()
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body(k)).encode(), {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=1200))
        out[k] = {"prompt_tokens": r["usage"]["prompt_tokens"], "seconds": round(time.time() - t, 1), "finish": r["choices"][0]["finish_reason"]}
    except Exception as e:
        out[k] = {"error": str(e)[:300]}
ts = [threading.Thread(target=go, args=(k,)) for k in range(n)]
[t.start() for t in ts]; [t.join() for t in ts]
print(json.dumps(out))
