#!/usr/bin/env python3
"""The table of kv-ttft.jsonl: for each prefix length and setting of the host tier, the times to the first token (median, least, most, count) of each kind of turn."""
import json
import statistics
import sys

rows = [json.loads(l) for l in open(sys.argv[1])]


def line(name, xs):
    xs = sorted(xs)
    if not xs:
        return f"  {name}: none"
    return f"  {name}: median {statistics.median(xs):.3f} s, {xs[0]:.3f} to {xs[-1]:.3f} s, n={len(xs)}  [{' '.join(f'{x:.3f}' for x in xs)}]"


for length in sorted({r["length"] for r in rows}):
    for mode in ("on", "off"):
        rs = [r for r in rows if r["length"] == length and r["tag"].startswith(mode + "-")]
        back = lambda r: ((r["stats"]["after_turn2"]["kv_host"] or {}).get("returned", 0) - (r["stats"]["after_others"]["kv_host"] or {}).get("returned", 0))
        spilled = lambda r: ((r["stats"]["after_turn1"]["kv_host"] or {}).get("stored", 0) - (r["stats"]["before"]["kv_host"] or {}).get("stored", 0))
        print(f"length {length}, host tier {mode}: {len({r['tag'] for r in rs})} starts, {len(rs)} conversations; prompt tokens of turn 2: "
              f"{min(r['turn2']['usage']['prompt_tokens'] for r in rs)} to {max(r['turn2']['usage']['prompt_tokens'] for r in rs)}")
        print(line("turn 2, blocks kept on the GPU (nothing between the turns)", [r["turn2"]["ttft_s"] for r in rs if r["kept_on_gpu"]]))
        for rep in (0, 1, 2):
            sel = [r for r in rs if r["repeat"] == rep]
            print(line(f"turn 2 after the others, conversation {rep + 1} of a start", [r["turn2"]["ttft_s"] for r in sel]))
            if mode == "on":
                print(f"      blocks copied back: {[back(r) for r in sel]}; evicted from the host by then: {[r['stats']['after_others']['kv_host']['evicted'] for r in sel]}")
        if mode == "on":
            print(line("turn 2 after the others, blocks copied back (> 0)", [r["turn2"]["ttft_s"] for r in rs if not r["kept_on_gpu"] and back(r) > 0]))
            print(line("turn 2 after the others, none copied back", [r["turn2"]["ttft_s"] for r in rs if not r["kept_on_gpu"] and back(r) == 0]))
            for rep in (-1, 0, 1, 2):
                sel = [r for r in rs if r["repeat"] == rep]
                name = "the conversation with nothing between its turns" if rep < 0 else f"conversation {rep + 1} of a start"
                print(line(f"turn 1, {name}", [r["turn1"]["ttft_s"] for r in sel]))
                print(f"      blocks stored on the host during it: {[spilled(r) for r in sel]}")
        else:
            print(line("turn 2 after the others, all", [r["turn2"]["ttft_s"] for r in rs if not r["kept_on_gpu"]]))
            print(line("turn 1, all", [r["turn1"]["ttft_s"] for r in rs]))
