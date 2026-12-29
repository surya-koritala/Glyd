#!/usr/bin/env python3
"""Text through `glyd serve` on a small random model (`glyd-engine logitsmodel CASE DIR --servable`) on a given kind of device: scripts/ci_serve_mac.sh.

usage: small_check.py URL DEVICE [exact]

DEVICE is what /v1/glyd/info must call the device (metal, cpu). The model's words are random characters: what is checked is what a client can rely on
whatever the weights write. The same request twice is the same reply; four requests at once are each answered whole; a conversation goes on from its first
reply; a stream's pieces are the reply; Anthropic's and Ollama's chats are answered. With `exact` (a server started with --exact-replies) each of the four
is, token by token, the reply it has alone.

The standard library alone. Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import json
import random
import sys
import threading
import traceback
import urllib.request

url, device, exact = sys.argv[1], sys.argv[2], "exact" in sys.argv[3:]
failures = []


def post(path, body, raw=False):
    q = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    with urllib.request.urlopen(q, timeout=120) as r:
        got = r.read()
    return got.decode() if raw else json.loads(got)


def get(path):
    with urllib.request.urlopen(url + path, timeout=30) as r:
        return json.load(r)


def said(prompt, tokens=24):
    """The token ids of the greedy reply to the ids `prompt`, all of `tokens`."""
    r = post("/v1/completions", {"prompt": prompt, "max_tokens": tokens, "temperature": 0, "ignore_eos": True, "return_token_ids": True})
    ids = r["choices"][0]["token_ids"]
    assert len(ids) == tokens, f"a reply of {len(ids)} tokens, not {tokens}"
    assert r["usage"]["prompt_tokens"] == len(prompt), f"{r['usage']} for a prompt of {len(prompt)}"
    return ids


def text(n, seed):
    # (ids every small model's vocabulary has: printable characters of the tokenizer the models are given)
    r = random.Random(seed)
    return [10 + r.randrange(90) for _ in range(n)]


def check(name):
    def run(f):
        try:
            f()
            print(f"PASS  {name}")
        except Exception as e:  # noqa: BLE001 (every failure is a line of its own)
            failures.append(name)
            print(f"FAIL  {name}: {e}")
            traceback.print_exc()

    return run


@check(f"the server says it runs on the {device}")
def _():
    d = get("/v1/glyd/info")["device"]
    assert d["kind"] == device, d


@check("the same request twice is the same reply")
def _():
    # (one longer than a prompt's first chunk of a small model, one of a few tokens)
    for n in (5, 300):
        a, b = said(text(n, n)), said(text(n, n))
        assert a == b, f"a prompt of {n}: {a}, then {b}"


@check("four at once are each answered whole" + (", each as it is alone" if exact else ""))
def _():
    prompts = [text(40 + 60 * i, 100 + i) for i in range(4)]
    alone = [said(p, 32) for p in prompts]
    got = [None] * 4

    def one(i):
        try:
            got[i] = said(prompts[i], 32)
        except Exception as e:  # noqa: BLE001 (said below, by its number)
            got[i] = str(e)

    users = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    [t.start() for t in users]
    [t.join() for t in users]
    wrong = [(i, g) for i, g in enumerate(got) if not isinstance(g, list)]
    assert not wrong, f"{wrong}"
    if exact:
        other = [i for i in range(4) if got[i] != alone[i]]
        assert not other, f"the replies {other} are others than alone"


@check("a conversation goes on, whole and as a stream")
def _():
    said_so_far = [{"role": "user", "content": "one two three"}]
    ask = {"model": "m", "max_tokens": 16, "temperature": 0, "ignore_eos": True}
    for turn in range(3):
        r = post("/v1/chat/completions", {**ask, "messages": said_so_far})
        words = r["choices"][0]["message"]["content"] or ""
        assert r["usage"]["completion_tokens"] == 16, r["usage"]
        said_so_far += [{"role": "assistant", "content": words}, {"role": "user", "content": f"and {turn}"}]
    whole = post("/v1/chat/completions", {**ask, "messages": said_so_far})["choices"][0]["message"]["content"] or ""
    lines = post("/v1/chat/completions", {**ask, "messages": said_so_far, "stream": True}, raw=True).splitlines()
    parts = [json.loads(line[6:]) for line in lines if line.startswith("data: ") and line != "data: [DONE]"]
    pieces = "".join((p["choices"][0]["delta"].get("content") or "") for p in parts if p.get("choices"))
    assert lines and "data: [DONE]" in lines, "the stream has no end"
    assert pieces == whole, f"the stream said {pieces!r}, the reply {whole!r}"


@check("Anthropic's and Ollama's chats are answered")
def _():
    ask = [{"role": "user", "content": "abc abc"}]
    a = post("/v1/messages", {"model": "m", "max_tokens": 8, "messages": ask})
    assert a["type"] == "message" and a["usage"]["output_tokens"] > 0, a
    o = post("/api/chat", {"model": "m", "messages": ask, "stream": False, "options": {"num_predict": 8}})
    assert o["done"] and o["eval_count"] > 0, o


print(f"{'FAILED ' + str(len(failures)) if failures else 'all passed'}")
sys.exit(len(failures))
