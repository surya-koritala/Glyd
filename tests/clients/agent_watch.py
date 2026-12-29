#!/usr/bin/env python3
"""agent_watch.py URL FILE: while an agent works, each request's prompt as the server counts it: a line in FILE for each, [its tokens, those found in the cache]. Read from /metrics
ten times a second, so the agent talks to the server with nothing between them; two requests that begin within a tenth of a second are one line. A line of FILE that another
program writes ("go") stays between them. The server tells what it found only where it was started with GLYD_ENGINE_CACHED_USAGE=1; without it the second number is null."""
import json
import sys
import time
import urllib.request

url, path = sys.argv[1:]
NAMES = ("glyd_prompt_tokens_total", "glyd_prefix_cache_hit_tokens_total")


def counts():
    text = urllib.request.urlopen(url + "/metrics", timeout=30).read().decode()
    of = dict(line.rsplit(" ", 1) for line in text.splitlines() if line.startswith(NAMES))
    return [int(float(of[n])) if n in of else None for n in NAMES]


was = counts()
while True:
    time.sleep(0.1)
    try:
        now = counts()
    except OSError:
        continue
    if now[0] > was[0]:
        with open(path, "a") as f:
            f.write(json.dumps([now[0] - was[0], None if now[1] is None else now[1] - was[1]]) + "\n")
        was = now
