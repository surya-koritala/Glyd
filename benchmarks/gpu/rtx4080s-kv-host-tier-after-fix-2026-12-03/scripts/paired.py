#!/usr/bin/env python3
"""The tier on against the tier off prompt by prompt: paired.py ON.jsonl OFF-SAME-SEEDS.jsonl. Each conversation of an `on` start is matched to the conversation
of the `off` start that was given the same seed (the same documents); the difference of the times to the first token, on less off, in milliseconds, for the
turns the tier is not meant to change (a first turn; a second turn whose blocks stayed on the GPU) and for the second turn after the others."""
import json
import statistics
import sys

on = [r for r in (json.loads(l) for l in open(sys.argv[1])) if r["tag"].startswith("on-")]
off = {}
for l in open(sys.argv[2]):
    r = json.loads(l)
    _, length, start = r["tag"].split("-")
    off[(int(length), int(start), r["repeat"])] = r


def line(name, xs):
    xs = sorted(xs)
    print(f"  {name}: median {statistics.median(xs):+.1f} ms, {xs[0]:+.1f} to {xs[-1]:+.1f}, n={len(xs)}; over +5 ms: {sum(x > 5 for x in xs)}, over +10 ms: {sum(x > 10 for x in xs)}"
          f"  [{' '.join(f'{x:+.0f}' for x in xs)}]")


for length in sorted({r["length"] for r in on}):
    pairs = []
    for r in on:
        if r["length"] != length:
            continue
        _, _, start = r["tag"].split("-")
        o = off.get((length, int(start), r["repeat"]))
        if o is None:
            continue
        if o["turn1"]["usage"]["prompt_tokens"] != r["turn1"]["usage"]["prompt_tokens"]:
            raise SystemExit(f"{r['tag']} repeat {r['repeat']}: not the same prompt")
        pairs.append((r, o))
    d = lambda turn: lambda p: 1e3 * (p[0][turn]["ttft_s"] - p[1][turn]["ttft_s"])
    print(f"prefix {length}: {len(pairs)} conversations, each with the tier on and off on the same documents; first token, on less off")
    line("turn 1, all", [d("turn1")(p) for p in pairs])
    for rep in (-1, 0, 1, 2):
        name = "the conversation with nothing between its turns" if rep < 0 else f"conversation {rep + 1} of a start"
        line(f"turn 1, {name}", [d("turn1")(p) for p in pairs if p[0]["repeat"] == rep])
    line("turn 2, blocks still on the GPU", [d("turn2")(p) for p in pairs if p[0]["kept_on_gpu"]])
    line("turn 2 after the others", [d("turn2")(p) for p in pairs if not p[0]["kept_on_gpu"]])
    tot = lambda t: lambda p: 1e3 * ((p[0][t]["total_s"] - p[0][t]["ttft_s"]) - (p[1][t]["total_s"] - p[1][t]["ttft_s"]))
    line("the 15 tokens after the first, turn 1", [tot("turn1")(p) for p in pairs])
    line("the 15 tokens after the first, turn 2", [tot("turn2")(p) for p in pairs])
