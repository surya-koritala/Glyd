#!/usr/bin/env python3
"""A long chat with a coding agent, played step by step against a server: does each step cost its new tokens and no more?

    python scripts/long_chat.py make CHAT.json [--tokens 100000] [--chars-a-token 4 | --server URL] [--picture 1280x800] [--every 11] [--pictures-at 81000,87000]
    python scripts/long_chat.py play CHAT.json http://127.0.0.1:8000 [--model NAME] [--slack 2048] [--most TOKENS] [--reply 64] [--cold EVERY] [--slower 0] [--out FILE]
    GLYD_CODE_PROGRAM=$PWD/scripts/long_chat.py glyd code -- run play CHAT.json door [...]
    python scripts/long_chat.py table A.json B.json...

`make` writes a chat of made-up text: a system prompt, tasks, tool calls with their results, thinking, a screenshot now and then, two in one message once, and a
summary that takes the place of the history near its end. The same words for the same numbers, and nothing in it is anybody's.

`play` sends the chat as an agent does, whole at each step, and asks the server for the ids of each prompt (`/v1/glyd/tokenize`) and for how many of them it found in
its cache (`usage`, for a request with a `cache_salt`). What a step's prompt has in common with one before it has to be found again, but for `--slack` tokens (a model
with recurrent states goes on from the last place its states are kept at). What the chat's template changed in the history since is not the cache's fault and is told
apart; at a step that asks for no thinking once, as an agent does after an answer that was all thinking, it is a failure too. `--slower S` also ends in a failure where a step's first token takes more than S times what its new tokens explain by the other steps of the run (a machine
with nothing else to do). `--cold N` asks every Nth step again in a cache of its own: the reply has to be the same words, or part where the two next words were as good as equally likely (within
`--tie` in log-probability, as rounding decides there), and the first word's log-probabilities within `--near` of each other. Exit code 1 where a step fails.

In the third form the script stands in for Glyd Code: `glyd code` opens it as it opens that, on the server that runs here, and its requests go by the door that Glyd Code's go by, with
the address and the key it is given, and no `cache_salt`: the door puts one in. (`--salted` has the script name one all the same, for a glyd whose door does not.)

A server takes so many pictures of one prompt (`--limit-mm-per-prompt`, 16 unless it is set). Of a chat with more the older ones are taken out here as Glyd Code does it, down to three quarters at
once and a note in the place of each: everything after the first of them is read again at that step, which has a row of its own in the table. (`--window 0`: they all stay.)

`table` puts runs side by side by the length of the chat. Only the standard library is used.
"""
import argparse
import base64
import http.client
import json
import os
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
    """The chat written, and where a server is given, its pieces made longer or shorter until it has as many of that model's tokens as was asked for."""
    a.scale = 1.0
    for _ in range(4 if a.server else 1):
        chat, about = written(a)
        if not a.server:
            break
        server, last = Server(a.server, None), next(k for k, s in enumerate(chat["steps"]) if s.get("gone"))
        messages = [m for s in chat["steps"][:last] for m in s["add"]]
        has = len(server.ids({"messages": window(messages, 16)[0], "tools": chat["tools"]}))
        print(f"{has} tokens where {about} were meant")
        if abs(has / about - 1) < 0.02:
            break
        a.scale *= about / has
    json.dump(chat, open(a.chat, "w"))
    print(f"{a.chat}: {len(chat['steps'])} steps, about {about} tokens, {sum(m['content'].count(p) for s in chat['steps'] for m in s['add'] if isinstance(m['content'], list) for p in m['content'] if p['type'] == 'image_url')} pictures")


def written(a):
    rng = random.Random(7)
    at = [int(n) for n in a.pictures_at.split(",")] if a.pictures_at else []
    wide, high = (int(n) for n in a.picture.split("x"))
    # (a short chat is made of shorter pieces)
    part = min(1.0, a.tokens / 40_000)
    chars = lambda tokens: int(tokens * a.chars_a_token * a.scale)
    # (about: a token stands for 32 x 32 pixels in most towers)
    seen = wide * high // 1024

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
    # (a picture that a tool read comes after its result, in a message of the user's, as Glyd Code sends it)
    shown = lambda name, *pictures: {"role": "user", "content": [{"type": "text", "text": name}, *pictures]}
    steps, tokens = [], 0

    def step(kind, *messages, size, **more):
        nonlocal tokens
        tokens += size
        steps.append({"kind": kind, "add": list(messages), "about": tokens, **more})

    system = {"role": "system", "content": "You are a coding agent. Use the tools, one at a time, and answer in one short sentence when a task is done.\n" + prose(2000 * part)}
    step("task", system, {"role": "user", "content": prose(60)}, size=int(2000 * part) + 100)
    since, turn = 0, 0
    while tokens < a.tokens:
        turn, since = turn + 1, since + 1
        if since == 14:
            # (a new task: templates drop the thinking of the turns before it)
            since = 0
            step("task", {"role": "assistant", "content": prose(40)}, {"role": "user", "content": prose(80)}, size=130)
        elif (at and tokens >= at[0]) or (a.every and turn % a.every == min(5, a.every - 1)):
            at = at[1:] if at and tokens >= at[0] else at
            step("picture", call("read", path=f"shots/{turn}.png"), result("The screenshot."), shown(f"{turn}.png", picture()), size=seen + 150)
        elif a.every and turn % 37 == 20:
            step("two pictures", call("read", path=f"shots/{turn}"), result("Two screenshots, before the change and after it."), shown(f"{turn}.png", picture(), picture()), size=2 * seen + 150)
        elif turn % 13 == 7:
            # (the step after an answer that was all thinking: no thinking this once, and the chat stays as it is)
            n = int(100 * max(part, 0.3))
            off = {"chat_template_kwargs": {"enable_thinking": False}}
            step("no thinking", call("shell", command="git status"), result(code(n)), size=n + 150, body=off, keeps=True)
        elif turn % 6 == 3:
            n = int(rng.randrange(1500, 4000) * part)
            step("file", call("read", path=f"src/{rng.choice(NAMES)}.rs"), result(code(n)), size=n + 150)
        else:
            n = int(rng.randrange(60, 900) * max(part, 0.3))
            step("tool", call("shell", command=f"grep -rn {rng.choice(NAMES)} src"), result(code(n)), size=n + 150)
    about = tokens
    # (a summary is asked for at the end of all of it, as a message of its own that does not stay; the history gives way to it, and the work goes on)
    asks = {"role": "user", "content": "Write a summary of the conversation, for whoever goes on with the work. Do not call tools. " + prose(60)}
    steps.append({"kind": "asks a summary", "add": [asks], "about": tokens, "gone": True})
    steps.append({"kind": "summary", "new": [system, {"role": "user", "content": "What was done so far:\n" + prose(700 * part)}], "add": [], "about": 2900})
    for n in (300, 500):
        step("tool", call("shell", command="cargo test"), result(code(n)), size=n + 150)
    tool = lambda name, arg: {"type": "function", "function": {"name": name, "description": prose(12), "parameters": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}
    return {"tools": [tool("read", "path"), tool("shell", "command")], "steps": steps}, about


def door():
    """What `glyd code` gives the program it opens: the address of its server, the key, and the model's name."""
    said = json.loads(os.environ["OPENCODE_CONFIG_CONTENT"])
    glyd = (said.get("providers") or said.get("provider"))["glyd"]
    return (glyd.get("settings") or glyd["options"])["baseURL"].removesuffix("/v1"), os.environ["GLYD_CODE_KEY"], next(iter(glyd["models"]))


class Server:
    def __init__(self, url, model):
        self.key = None
        if url == "door":
            url, self.key, model = door()
        self.at = urllib.parse.urlparse(url)
        self.model = model or json.loads(self.ask("GET", "/v1/models"))["data"][0]["id"]

    def open(self, method, path, body=None):
        c = http.client.HTTPConnection(self.at.hostname, self.at.port or 80, timeout=1800)
        key = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        c.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json", **key})
        r = c.getresponse()
        if r.status != 200:
            self.refuse(f"{path}: {r.status} {r.read()[:600]}")
        return r

    def refuse(self, why):
        sys.exit(why)

    def ask(self, method, path, body=None):
        return self.open(method, path, body).read()

    def ids(self, chat):
        v = json.loads(self.ask("POST", "/v1/glyd/tokenize", {**chat, "model": self.model, "return_tokens": True}))
        self.most = v.get("max_model_len") or 1 << 40
        return v["tokens"]

    def reply(self, chat, salt, most, likely=False, more=None):
        """One step: the seconds to its first token, its tokens, its words, and the tokens found of its prompt."""
        chat = {**chat, "logprobs": True, "top_logprobs": 8, "return_tokens_as_token_ids": True} if likely else chat
        body = {**chat, "model": self.model, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": most, "temperature": 0, "ignore_eos": True}
        t0 = time.monotonic()
        body = {**body, **({"cache_salt": salt} if salt else {}), **(more or {})}
        r = self.open("POST", "/v1/chat/completions", {**body, "tool_choice": "none", "return_token_ids": True})
        first, words, ids, usage, likely = None, "", [], {}, []
        for line in r:
            if not line.startswith(b"data: {"):
                continue
            v = json.loads(line[6:])
            if "error" in v:
                self.refuse(f"the server: {v['error']}")
            usage = v.get("usage") or usage
            for c in v.get("choices", []):
                said = (c["delta"].get("reasoning_content") or "") + (c["delta"].get("content") or "")
                ids += c.get("token_ids") or []
                likely += (c.get("logprobs") or {}).get("content") or []
                if first is None and (said or c.get("token_ids")):
                    first = time.monotonic() - t0
                words += said
        took = time.monotonic() - t0
        n = usage.get("completion_tokens", 0)
        first = took if first is None else first
        return {
            "first": first,
            "took": took,
            "rate": (n - 1) / (took - first) if n > 1 and took > first else 0.0,
            "words": words,
            "ids": ids,
            "likely": [{t["token"]: t["logprob"] for t in at.get("top_logprobs", [])} for at in likely],
            "found": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "prompt": usage.get("prompt_tokens", 0),
        }


GONE = "[This picture was taken out so that the request is smaller. Do not say from memory what was in it. Read it again if it is needed.]"


def window(messages, most):
    """The messages as Glyd Code sends them to a server that takes `most` pictures, and how many of them it left out: once there are more, the oldest go until three quarters are left."""
    pictures = sum(p["type"] == "image_url" for m in messages if isinstance(m["content"], list) for p in m["content"])
    cut = 0
    for n in range(1, pictures + 1):
        if most and n - cut > most:
            cut = n - max(1, most * 3 // 4)
    if not cut:
        return messages, 0
    out, left = [], cut
    for m in messages:
        if isinstance(m["content"], list) and left:
            parts = []
            for p in m["content"]:
                gone = p["type"] == "image_url" and left > 0
                left -= gone
                parts.append({"type": "text", "text": GONE} if gone else p)
            m = {**m, "content": parts}
        out.append(m)
    return out, cut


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
    # (by the door as Glyd Code asks: it names no scope)
    own = None if a.server == "door" and not a.salted else salt
    history, before, rows, bad, out = [], [], [], 0, 0
    print(f"{server.model} at {a.server}")
    print(f"{'step':>4} {'':12} {'prompt':>7} {'new':>6} {'changed':>7} {'found':>7} {'read':>6} {'first s':>8} {'tok/s':>6}")
    for k, step in enumerate(chat["steps"]):
        messages = list(step.get("new", history)) + step["add"]
        history = history if step.get("gone") else messages
        messages, cut = window(messages, a.window)
        moved, out = cut > out, cut
        ask = {"messages": messages, "tools": chat["tools"], **step.get("body", {})}
        ids = server.ids(ask)
        if len(ids) + a.reply + 8 >= (a.most or server.most) and "new" not in step:
            continue
        # (a prompt of the history that this one goes on from: the longest start that any before it had)
        held = max((common(ids, b) for b in before), default=0)
        last = len(before[-1]) if before else 0
        colds = a.cold and k % a.cold == a.cold - 1
        got = server.reply(ask, own, a.reply, colds)
        read = got["prompt"] - got["found"]
        row = {
            "step": k,
            "kind": "old ones out" if moved else step["kind"],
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
        if step.get("keeps") and row["changed"] > a.slack:
            row["why"].append(f"asked for no thinking, and {row['changed']} tokens of the chat are not what they were")
        # (the last token of a prompt is always run; after a summary what was run before is the system prompt with the tools)
        # (a step after one that was asked again: that reading of the whole chat has just taken places among the states that are kept)
        slack = a.slack * (4 if rows and "cold_first" in rows[-1] else 1)
        if got["found"] < min(held, len(ids) - 1) - slack:
            row["why"].append(f"{held} of its tokens were run before, and {got['found']} found")
        if colds:
            cold = server.reply(ask, f"{salt}-cold-{k}", a.reply, True)
            row["cold_first"] = cold["first"]
            if cold["found"]:
                row["why"].append(f"a cache of its own had {cold['found']} tokens")
            x, y = cold["likely"], got["likely"]
            if x and y:
                row["apart"] = max((abs(x[0][t] - y[0][t]) for t in x[0].keys() & y[0].keys()), default=99.0)
                if row["apart"] > a.near:
                    row["why"].append(f"the first word's log-probabilities are {row['apart']:.3f} apart from those with nothing found")
            if cold["ids"] != got["ids"]:
                n = common(cold["ids"], got["ids"])
                two = sorted(x[n].values(), reverse=True)[:2] if n < len(x) else []
                row["differs_at"], row["tie"] = n, two[0] - two[1] if len(two) == 2 else 99.0
                if row["tie"] > a.tie:
                    row["why"].append(f"another reply from token {n} on than with nothing found, where the likeliest word led by {row['tie']:.3f}")
        before = before[-40:] + [ids + got["ids"]]
        rows.append(row)
        print(
            f"{k:>4} {row['kind']:12} {row['prompt']:>7} {row['new']:>6} {row['changed']:>7} {row['found']:>7} {read:>6} {row['first']:>8.3f} {row['rate']:>6.1f}"
            + (f"  cold {row['cold_first']:.3f}, {row.get('apart', 0):.3f} apart" if "cold_first" in row else "")
            + (f", a tie at token {row['differs_at']} ({row['tie']:.3f})" if "differs_at" in row else "")
            + "".join(f"\n     FAIL {w}" for w in row["why"]),
            flush=True,
        )
        bad += bool(row["why"])
        if a.out:
            # (after each step: a run that is stopped has said what it saw)
            json.dump({"model": server.model, "label": a.label or a.server, "rows": rows}, open(a.out, "w"))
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
    if rows and not any(r["found"] for r in rows):
        bad += 1
        print("FAIL the server never says that it found anything (usage.prompt_tokens_details.cached_tokens)")
    print(f"{len(rows)} steps, {bad} failed; a token read takes {each * 1e3:.3f} ms, a step with little to read {least:.3f} s")
    sys.exit(1 if bad else 0)


def table(a):
    runs = [json.load(open(f)) for f in a.runs]
    edges = [0, 5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000, 1 << 40]
    kinds = [
        ("text", lambda r: "picture" not in r["kind"] and "out" not in r["kind"]),
        ("a new picture", lambda r: "picture" in r["kind"]),
        ("a new picture, and old ones taken out", lambda r: "out" in r["kind"]),
    ]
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
    # (as `glyd code` asks the program that it opens: who it is, whether it takes the settings, to run, and which conversations it has)
    said = [w for w in sys.argv[1:] if w != "--standalone"]
    if said[:1] == ["--version"]:
        return print("Glyd Code 0, scripts/long_chat.py in its place")
    if said[:1] == ["models"]:
        return print(f"glyd/{door()[2]}")
    if said[:1] == ["session"]:
        return print("[]")
    sys.argv[1:] = said[1:] if said[:1] == ["run"] else said
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    of = ap.add_subparsers(required=True)
    m = of.add_parser("make")
    m.add_argument("chat")
    m.add_argument("--tokens", type=int, default=100_000)
    m.add_argument("--chars-a-token", type=float, default=4.0)
    m.add_argument("--picture", default="1280x800")
    m.add_argument("--every", type=int, default=11, help="a picture every so many steps (0: none)")
    m.add_argument("--pictures-at", help="a picture where the chat is so long, in tokens: 81000,87000")
    m.add_argument("--server", help="whose model's tokens are counted")
    m.set_defaults(run=make)
    p = of.add_parser("play")
    p.add_argument("chat")
    p.add_argument("server")
    p.add_argument("--model")
    p.add_argument("--salted", action="store_true", help="by the door too, the chat names a cache_salt of its own")
    p.add_argument("--slack", type=int, default=2048, help="the tokens between two places a model's states are kept at, where it has any: a step of a prompt's reading")
    p.add_argument("--window", type=int, default=16, help="the pictures that the server takes of one prompt; older ones are taken out as Glyd Code does it (0: none is)")
    p.add_argument("--most", type=int, default=0)
    p.add_argument("--reply", type=int, default=64)
    p.add_argument("--cold", type=int, default=0)
    p.add_argument("--slower", type=float, default=0.0)
    p.add_argument("--tie", type=float, default=0.1)
    p.add_argument("--near", type=float, default=0.2)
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
