#!/usr/bin/env python3
"""A long chat with a coding agent, played step by step against a server: does each step cost its new tokens and no more?

    python scripts/long_chat.py make CHAT.json [--tokens 100000] [--chars-a-token 4] [--picture 1280x800]
    python scripts/long_chat.py play CHAT.json http://127.0.0.1:8000 [--model NAME] [--slack 512] [--most TOKENS] [--reply 64] [--cold EVERY] [--slower 0] [--out FILE]
    python scripts/long_chat.py table A.json B.json...

`make` writes a chat of made-up text: a system prompt, tasks, tool calls with their results, thinking, a screenshot now and then, two in one message once, and a
summary that takes the place of the history near its end. The same words for the same numbers, and nothing in it is anybody's.

`play` sends the chat as an agent does, whole at each step, and asks the server for the ids of each prompt (`/v1/glyd/tokenize`) and for how many of them it found in
its cache (`usage`, for a request with a `cache_salt`). What a step's prompt has in common with one before it has to be found again, but for `--slack` tokens (a model
with recurrent states goes on from the last place its states are kept at). What the chat's template changed in the history since is not the cache's fault and is told
apart. `--slower S` also ends in a failure where a step's first token takes more than S times what its new tokens explain by the other steps of the run (a machine
with nothing else to do). `--cold N` asks every Nth step again in a cache of its own: the reply has to be the same words. Exit code 1 where a step fails.

`table` puts runs side by side by the length of the chat. Only the standard library is used.
"""
import argparse
import base64
import http.client
import json
import random
import statistics
import struct
import sys
import time
import urllib.parse
import zlib

WORDS = (
    "the build reads each file once and keeps what it said about the parser while the second pass walks over every block that a loop may enter from outside so a value "
    "written there is not lost when the queue is empty and the worker waits for the next message from its peer which may never come if the socket was closed before"
).split()
NAMES = "queue parser socket buffer index worker cache session window cursor ledger bucket".split()


def png(w, h, rng):
    """A made-up screenshot: windows, lines of little marks as text is, and a bar."""
    rows = [bytearray(b"\xf4\xf4\xf6" * w) for _ in range(h)]

    def box(x0, y0, x1, y1, c):
        for y in range(max(0, y0), min(h, y1)):
            rows[y][3 * max(0, x0) : 3 * min(w, x1)] = bytes(c) * (min(w, x1) - max(0, x0))

    box(0, 0, w, h // 25, (40, 44, 52))
    for _ in range(3):
        x, y = rng.randrange(w // 2), rng.randrange(h // 20, h // 2)
        wide, high = rng.randrange(w // 3, w // 2), rng.randrange(h // 4, h // 2)
        box(x, y, x + wide, y + high, (255, 255, 255))
        box(x, y, x + wide, y + h // 40, [rng.randrange(60, 220) for _ in range(3)])
        for line in range(y + h // 25, y + high - 8, 14):
            at = x + 8
            while at < x + wide - 30 and rng.random() < 0.93:
                n = rng.randrange(6, 40)
                box(at, line, min(at + n, x + wide - 8), line + 7, (70, 70, 80))
                at += n + 6
    raw = zlib.compress(b"".join(b"\0" + bytes(r) for r in rows), 6)
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", raw) + chunk(b"IEND", b"")


def make(a):
    rng = random.Random(7)
    wide, high = (int(n) for n in a.picture.split("x"))
    chars = lambda tokens: int(tokens * a.chars_a_token)

    def prose(tokens):
        out, n = [], 0
        while n < chars(tokens):
            out.append(rng.choice(WORDS))
            n += len(out[-1]) + 1
        return " ".join(out)

    def code(tokens):
        out, n = [], 0
        while n < chars(tokens):
            x, y = rng.choice(NAMES), rng.choice(NAMES)
            out.append(f"{len(out) + 1:5}\t    let {x}_{rng.randrange(100)} = self.{y}.{rng.choice(NAMES)}({rng.randrange(4096)})?; // {' '.join(rng.choices(WORDS, k=5))}")
            n += len(out[-1]) + 1
        return "\n".join(out)

    picture = lambda: {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(wide, high, rng)).decode()}}
    calls = 0

    def call(name, **args):
        nonlocal calls
        calls += 1
        said = {"id": f"call_{calls}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
        return {"role": "assistant", "content": prose(12), "reasoning_content": prose(rng.randrange(40, 160)), "tool_calls": [said]}

    result = lambda content: {"role": "tool", "tool_call_id": f"call_{calls}", "content": content}
    steps, tokens = [], 0

    def step(kind, *messages, size):
        nonlocal tokens
        tokens += size
        steps.append({"kind": kind, "add": list(messages), "about": tokens})

    system = {"role": "system", "content": "You are a coding agent. Use the tools, one at a time, and answer in one short sentence when a task is done.\n" + prose(2000)}
    step("task", system, {"role": "user", "content": prose(60)}, size=2100)
    since, turn = 0, 0
    while tokens < a.tokens:
        turn, since = turn + 1, since + 1
        if since == 14:
            # (a new task: templates drop the thinking of the turns before it)
            since = 0
            step("task", {"role": "assistant", "content": prose(40)}, {"role": "user", "content": prose(80)}, size=130)
        elif turn % 11 == 5:
            step("picture", call("read", path=f"shots/{turn}.png"), result([{"type": "text", "text": "The screenshot:"}, picture()]), size=1200)
        elif turn % 37 == 20:
            step("two pictures", call("read", path=f"shots/{turn}"), result([picture(), {"type": "text", "text": "and after the change:"}, picture()]), size=2200)
        elif turn % 6 == 3:
            n = rng.randrange(1500, 4000)
            step("file", call("read", path=f"src/{rng.choice(NAMES)}.rs"), result(code(n)), size=n + 150)
        else:
            n = rng.randrange(60, 900)
            step("tool", call("shell", command=f"grep -rn {rng.choice(NAMES)} src"), result(code(n)), size=n + 150)
    # (the history gives way to a summary of it, and the work goes on)
    steps.append({"kind": "summary", "new": [system, {"role": "user", "content": "What was done so far:\n" + prose(700)}], "add": [], "about": 2900})
    for n in (300, 500):
        step("tool", call("shell", command="cargo test"), result(code(n)), size=n + 150)
    tool = lambda name, arg: {"type": "function", "function": {"name": name, "description": prose(12), "parameters": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}
    json.dump({"tools": [tool("read", "path"), tool("shell", "command")], "steps": steps}, open(a.chat, "w"))
    print(f"{a.chat}: {len(steps)} steps, about {tokens} tokens, {sum(str(s).count('image_url') // 2 for s in steps)} pictures")


class Server:
    def __init__(self, url, model):
        self.at = urllib.parse.urlparse(url)
        self.model = model or json.loads(self.ask("GET", "/v1/models"))["data"][0]["id"]

    def open(self, method, path, body=None):
        c = http.client.HTTPConnection(self.at.hostname, self.at.port or 80, timeout=1800)
        c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            sys.exit(f"{path}: {r.status} {r.read()[:600]}")
        return r

    def ask(self, method, path, body=None):
        return self.open(method, path, body).read()

    def ids(self, chat):
        v = json.loads(self.ask("POST", "/v1/glyd/tokenize", {**chat, "model": self.model, "return_tokens": True}))
        return v["tokens"]

    def reply(self, chat, salt, most):
        """One step: the seconds to its first token, its tokens, its words, and the tokens found of its prompt."""
        body = {**chat, "model": self.model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": most, "temperature": 0, "ignore_eos": True}
        t0 = time.monotonic()
        r = self.open("POST", "/v1/chat/completions", {**body, "cache_salt": salt, "tool_choice": "none", "return_token_ids": True})
        first, words, ids, usage = None, "", [], {}
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            v = json.loads(line[6:])
            if "error" in v:
                sys.exit(f"the server: {v['error']}")
            usage = v.get("usage") or usage
            for c in v.get("choices", []):
                said = (c["delta"].get("reasoning_content") or "") + (c["delta"].get("content") or "")
                ids += c.get("token_ids") or []
                if first is None and (said or c.get("token_ids")):
                    first = time.monotonic() - t0
                words += said
        took = time.monotonic() - t0
        n = usage.get("completion_tokens", 0)
        first = took if first is None else first
        return {
            "first": first,
            "rate": (n - 1) / (took - first) if n > 1 and took > first else 0.0,
            "words": words,
            "ids": ids,
            "found": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "prompt": usage.get("prompt_tokens", 0),
        }


def common(a, b):
    n = min(len(a), len(b))
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if a[:mid] == b[:mid] else (lo, mid)
    return lo


def play(a):
    chat, server = json.load(open(a.chat)), Server(a.server, a.model)
    salt = f"long-chat-{time.time()}"
    history, before, rows, bad = [], [], [], 0
    print(f"{server.model} at {a.server}")
    print(f"{'step':>4} {'':12} {'prompt':>7} {'new':>6} {'changed':>7} {'found':>7} {'read':>6} {'first s':>8} {'tok/s':>6}")
    for k, step in enumerate(chat["steps"]):
        history = list(step.get("new", history)) + step["add"]
        ask = {"messages": history, "tools": chat["tools"]}
        ids = server.ids(ask)
        if a.most and len(ids) + a.reply >= a.most and "new" not in step:
            continue
        # (a prompt of the history that this one goes on from: the longest start that any before it had)
        held = max((common(ids, b) for b in before), default=0)
        last = len(before[-1]) if before else 0
        got = server.reply(ask, salt, a.reply)
        read = got["prompt"] - got["found"]
        row = {
            "step": k,
            "kind": step["kind"],
            "prompt": len(ids),
            # what was added since the last step, and what of the history is not as it was then
            "new": len(ids) - min(last, held) if "new" not in step else len(ids) - held,
            "changed": max(0, last - held) if "new" not in step else 0,
            **{n: got[n] for n in ("found", "first", "rate")},
            "read": read,
            "why": [],
        }
        if got["prompt"] != len(ids):
            row["why"].append(f"the prompt ran as {got['prompt']} tokens and was told as {len(ids)}")
        # (the last token of a prompt is always run)
        if got["found"] < min(held, len(ids) - 1) - a.slack:
            row["why"].append(f"{held} of its tokens were run before, and {got['found']} found")
        if a.cold and k % a.cold == a.cold - 1:
            cold = server.reply(ask, f"{salt}-cold-{k}", a.reply)
            row["cold_first"] = cold["first"]
            if cold["found"]:
                row["why"].append(f"a cache of its own had {cold['found']} tokens")
            if cold["ids"] != got["ids"]:
                n = common(cold["ids"], got["ids"])
                row["differs_at"] = n
                row["why"].append(f"another reply from token {n} on than with nothing found")
        before = before[-40:] + [ids + got["ids"]]
        rows.append(row)
        print(
            f"{k:>4} {row['kind']:12} {row['prompt']:>7} {row['new']:>6} {row['changed']:>7} {row['found']:>7} {read:>6} {row['first']:>8.3f} {row['rate']:>6.1f}"
            + (f"  cold {row['cold_first']:.3f}" if "cold_first" in row else "")
            + "".join(f"\n     FAIL {w}" for w in row["why"]),
            flush=True,
        )
        bad += bool(row["why"])
    # what a token read costs, by the steps themselves: the median, so that a few slow ones do not make themselves the rule
    big = [r for r in rows if r["read"] >= 256]
    each = statistics.median(r["first"] / r["read"] for r in big) if big else 0.0
    least = statistics.median(r["first"] for r in rows if r["read"] < 256) if len(big) < len(rows) else 0.0
    if a.slower:
        for r in rows:
            explained = least + each * r["read"]
            if r["first"] > a.slower * explained:
                bad += 1
                print(f"FAIL step {r['step']} ({r['kind']}): {r['first']:.3f} s to the first token, and its {r['read']} tokens read explain {explained:.3f}")
    if a.out:
        json.dump({"model": server.model, "label": a.label or a.server, "rows": rows}, open(a.out, "w"))
    print(f"{len(rows)} steps, {bad} failed; a token read takes {each * 1e3:.3f} ms, a step with little to read {least:.3f} s")
    sys.exit(1 if bad else 0)


def table(a):
    runs = [json.load(open(f)) for f in a.runs]
    edges = [0, 5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000, 1 << 40]
    kinds = [("text", lambda r: "picture" not in r["kind"]), ("a new picture", lambda r: "picture" in r["kind"])]
    print("| Chat, tokens | Step | " + " | ".join(f"{r['label']}: first token, s | tokens/s" for r in runs) + " |")
    print("| --- | --- |" + " --- | --- |" * len(runs))
    for lo, hi in zip(edges, edges[1:]):
        for name, of in kinds:
            cells = []
            for run in runs:
                rows = [r for r in run["rows"] if lo <= r["prompt"] < hi and of(r)]
                if rows:
                    first = [r["first"] for r in rows]
                    cells.append(f"{statistics.median(first):.2f} (up to {max(first):.2f}, {len(rows)} steps) | {statistics.median(r['rate'] for r in rows):.0f}")
            if len(cells) == len(runs):
                print(f"| {lo:,} to {hi:,} | {name} | " + " | ".join(cells) + " |" if hi < 1 << 40 else f"| over {lo:,} | {name} | " + " | ".join(cells) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    of = ap.add_subparsers(required=True)
    m = of.add_parser("make")
    m.add_argument("chat")
    m.add_argument("--tokens", type=int, default=100_000)
    m.add_argument("--chars-a-token", type=float, default=4.0)
    m.add_argument("--picture", default="1280x800")
    m.set_defaults(run=make)
    p = of.add_parser("play")
    p.add_argument("chat")
    p.add_argument("server")
    p.add_argument("--model")
    p.add_argument("--slack", type=int, default=512)
    p.add_argument("--most", type=int, default=0)
    p.add_argument("--reply", type=int, default=64)
    p.add_argument("--cold", type=int, default=0)
    p.add_argument("--slower", type=float, default=0.0)
    p.add_argument("--label")
    p.add_argument("--out")
    p.set_defaults(run=play)
    t = of.add_parser("table")
    t.add_argument("runs", nargs="+")
    t.set_defaults(run=table)
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
