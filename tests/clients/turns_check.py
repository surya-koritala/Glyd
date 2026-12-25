"""Conversations of several turns with a server whose pools hold no more than a few of them, so that they leave the GPU between
their turns and come back from the computer's memory (scripts/ci_serve_small.sh).

usage: turns_check.py URL CTX OUT

Four conversations of three turns. Between the turns, prompts of other text that together are larger than the server's pools; and
blocks must have come back from the computer's memory by the end of the second turns and of the third. In the first two turns
every request is alone, and each turn is asked twice: with a penalty so large that no token is said again, and without one. A
small random model says its last token on and on, whatever stood before it; under the penalty it says what the whole text makes
of it. The replies without one are those a draft head guesses in. OUT gets the token ids of all of them, a line each, for the
script to hold to those of another server. The third turns are asked at once and held to their length alone: how their rows share
passes is cut by when each came. Fails where a reply is short, where the server went away, or where no block came back. A server
weighs a copy back against running the prompt again and may well leave it; the one checked here is told to take every copy
(GLYD_ENGINE_KV_HOST_BACK=1), and that its callers are one user, so that it says how many came back
(GLYD_ENGINE_CACHED_USAGE=1).
"""
import json
import random
import sys
import threading
import time
import urllib.request

url, ctx, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
USERS, REPLY = 4, 48


def ask(prompt, tokens, **more):
    """The token ids of the reply."""
    body = {"prompt": prompt, "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "return_token_ids": True, **more}
    q = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=60) as r:
        ids = json.load(r)["choices"][0]["token_ids"]
    if len(ids) != tokens:
        sys.exit(f"a reply of {len(ids)} tokens, not {tokens}")
    return ids


def text(n, seed):
    r = random.Random(seed)
    # (ids every small model's vocabulary has, past the first few, which are special tokens in some)
    return [4 + r.randrange(200) for _ in range(n)]


def leave(seed):
    """Prompts of other text, more of them than the pools hold beside each other."""
    # (the blocks to give up next go out beside the steps, and what a step left owed goes by the next)
    time.sleep(0.2)
    long = ctx * 3 // 4
    for i in range((USERS * ctx) // long + 2):
        ask(text(long, 1000 + 50 * seed + i), 4)


def back(turn, before):
    """The blocks that have come back from the computer's memory since the start: more than `before`."""
    with urllib.request.urlopen(url + "/stats", timeout=60) as r:
        host = json.load(r)["kv_host"]
    if host["returned"] is None:
        sys.exit("  the server does not say how many blocks came back: it is to be started with GLYD_ENGINE_CACHED_USAGE=1")
    if host["returned"] <= before:
        sys.exit(f"  no block came back from the computer's memory for the {turn} turns, which so say nothing of one that does: {host}")
    print(f"  the {turn} turns: {host['returned'] - before} blocks came back from the computer's memory")
    return host["returned"]


said = [text(ctx // 2 + 100 + 20 * u, u + 1) for u in range(USERS)]
lines = []
for turn in ("first", "second"):
    for u in range(USERS):
        ids = ask(said[u], REPLY, repetition_penalty=1000.0)
        alike = ask(said[u], REPLY)
        lines += [f"the {turn} turn of conversation {u + 1}, {name}: {' '.join(map(str, x))}" for name, x in (("no token twice", ids), ("no penalty", alike))]
        said[u] += ids + text(20, 100 + u)
    came = 0 if turn == "first" else back(turn, 0)
    leave(len(lines))
last = [None] * USERS


def one(u):
    last[u] = ask(said[u], REPLY)


threads = [threading.Thread(target=one, args=(u,)) for u in range(USERS)]
[t.start() for t in threads]
[t.join() for t in threads]
if None in last:
    sys.exit("a reply asked at once with others did not come")
# (the last turns' blocks go out once they have ended)
time.sleep(1)
back("third", came)
with open(out, "w") as f:
    f.write("\n".join(lines) + "\n")
