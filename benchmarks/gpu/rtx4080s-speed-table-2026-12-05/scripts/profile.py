#!/usr/bin/env python3
"""Glyd's own timing of its passes (a server started with GLYD_PROF=1, docs/bench.md), as text. usage: profile.py prof-TAG.json... > profile.txt
For each kind of pass: how many ran, the prompt tokens of one, its GPU time and its largest operations; for each kind of step its wall time, the GPU's
and the rest (the host's). Kinds that ran fewer than 20 times and hold no prompt are left out."""
import json, os, sys

for f in sys.argv[1:]:
    d = json.load(open(f))
    print("== " + os.path.basename(f)[5:-5])
    for p in d["passes"]:
        if p["passes"] < 20 and "prompt" not in p["kind"]:
            continue
        print("pass  %-44s %5d passes, %5.0f prompt tokens, %8.3f ms on the GPU" % (p["kind"], p["passes"], p["prompt_tokens"], p["gpu_ms"]))
        for o in sorted(p["ops"], key=lambda o: -o["ms"])[:6]:
            print("        %-58s %8.3f ms %5.1f%%" % (o["op"], o["ms"], 100 * o["share"]))
    for s in d["steps"]:
        if s["calls"] < 20 and "prompt" not in s["kind"]:
            continue
        print("step  %-44s %5d calls, wall %8.3f ms, GPU %8.3f ms, the rest %7.3f ms" % (s["kind"], s["calls"], s["wall_ms"], s["gpu_ms"], s["host_ms"]))
