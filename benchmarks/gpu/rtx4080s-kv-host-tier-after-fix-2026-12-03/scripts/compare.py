#!/usr/bin/env python3
"""The before and after table: compare.py BEFORE.jsonl AFTER.jsonl. Median, least to most and count of the time to the first token (seconds) of each kind of
turn of kv-ttft.jsonl (scripts/ttft.py), with the host tier off and on, before the change and after it. Standard library only."""
import json
import statistics
import sys


def load(path):
    return [json.loads(l) for l in open(path)]


def fig(xs):
    xs = sorted(xs)
    if not xs:
        return "none"
    return f"{statistics.median(xs):.3f} ({xs[0]:.3f} to {xs[-1]:.3f}, n={len(xs)})"


def kv(r, part, key):
    return ((r["stats"][part].get("kv_host") or {}).get(key, 0))


def back(r):
    return kv(r, "after_turn2", "returned") - kv(r, "after_others", "returned")


def kinds(rows, length, mode):
    rs = [r for r in rows if r["length"] == length and r["tag"].startswith(mode + "-")]
    out = {}
    out["turn 2, blocks still on the GPU"] = [r["turn2"]["ttft_s"] for r in rs if r["kept_on_gpu"]]
    for rep in (0, 1, 2):
        out[f"turn 2 after the others, conversation {rep + 1} of a start"] = [r["turn2"]["ttft_s"] for r in rs if r["repeat"] == rep]
    if mode == "on":
        out["turn 2 after the others, blocks copied back"] = [r["turn2"]["ttft_s"] for r in rs if not r["kept_on_gpu"] and back(r) > 0]
        out["turn 2 after the others, none copied back"] = [r["turn2"]["ttft_s"] for r in rs if not r["kept_on_gpu"] and back(r) == 0]
    out["turn 2 after the others, all"] = [r["turn2"]["ttft_s"] for r in rs if not r["kept_on_gpu"]]
    out["turn 1, the conversation with nothing between its turns"] = [r["turn1"]["ttft_s"] for r in rs if r["repeat"] < 0]
    for rep in (0, 1, 2):
        out[f"turn 1, conversation {rep + 1} of a start"] = [r["turn1"]["ttft_s"] for r in rs if r["repeat"] == rep]
    out["turn 1, all"] = [r["turn1"]["ttft_s"] for r in rs]
    return out


before, after = load(sys.argv[1]), load(sys.argv[2])
for length in sorted({r["length"] for r in after}):
    print(f"\nprefix {length}\n")
    print("| turn | tier off, before | tier off, after | tier on, before | tier on, after |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    b_off, a_off, b_on, a_on = (kinds(before, length, "off"), kinds(after, length, "off"), kinds(before, length, "on"), kinds(after, length, "on"))
    for k in a_on:
        print(f"| {k} | {fig(b_off.get(k, []))} | {fig(a_off.get(k, []))} | {fig(b_on[k])} | {fig(a_on[k])} |")
    rs = [r for r in after if r["length"] == length and r["tag"].startswith("on-") and not r["kept_on_gpu"]]
    print(f"\nafter, tier on: blocks copied back in turn 2 by conversation of a start: " + "; ".join(str([back(r) for r in rs if r["repeat"] == rep]) for rep in (0, 1, 2)))
    last = {}
    for r in [r for r in after if r["length"] == length and r["tag"].startswith("on-")]:
        last[r["tag"]] = r["stats"]["after_turn2"]["kv_host"]
    print("after, tier on, /stats kv_host at the end of each start (declined, waited, owed, out and back bytes a second): "
          + "; ".join(f"{h.get('declined')}, {h.get('waited')}, {h.get('owed')}, {h.get('out_bytes_per_s')}, {h.get('back_bytes_per_s')}" for h in last.values()))
