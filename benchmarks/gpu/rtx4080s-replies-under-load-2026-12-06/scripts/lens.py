#!/usr/bin/env python3
"""Prompts of several lengths, one new token each, one after another: the server's trace (GLYD_ENGINE_TRACE_SCHED) has each prompt pass's time.

usage: lens.py URL MODEL ENGINE PROMPTS.json USERS OUT.tsv      (session.sh's client, CLIENT=lens.py)
Each length three times, each time the start of another of the short prompts (no two requests begin alike, so nothing is found in the cache).
"""
import http.client, json, sys, urllib.parse

URL, MODEL, ENGINE, PROMPTS, USERS, OUT = sys.argv[1:7]
u = urllib.parse.urlparse(URL)
short = json.load(open(PROMPTS))["short"]
k = 0
with open(OUT, "w") as f:
    for rep in range(3):
        for n in [1, 8, 16, 17, 32, 48, 64, 65, 80, 100]:
            c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
            c.request("POST", "/v1/completions", json.dumps({"model": MODEL, "prompt": short[k][:n], "max_tokens": 1, "temperature": 0}), {"Content-Type": "application/json"})
            d = json.loads(c.getresponse().read())
            f.write("%d\t%d\t%d\n" % (n, k, d["usage"]["prompt_tokens"]))
            c.close()
            k += 1
