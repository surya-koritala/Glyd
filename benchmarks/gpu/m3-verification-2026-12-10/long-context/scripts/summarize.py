#!/usr/bin/env python3
"""The record's files from the long-context runs' out/ directory: each run's requests as they were printed (JSON lines), what the server said of its plan
and what /v1/glyd/info and /stats said of its keys and values, the card's memory before the start and at its most, and `fit`'s plans.

    summarize.py OUT DEST RUN...   (OUT: the runs' out/; DEST: the record's directory for these files)
"""
import json
import os
import sys

out, dest, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(dest, exist_ok=True)
banner = ("==", "CUDA Version", "Container image", "This container image", "By pulling", "https://developer.nvidia.com", "A copy of this license")
fits = [l for l in open(os.path.join(out, "fits.txt")).read().splitlines() if l.strip() and not l.startswith(banner) or l.startswith("=== ")]
open(os.path.join(dest, "fits.txt"), "w").write("\n".join(fits) + "\n")
with open(os.path.join(dest, "runs.txt"), "w") as w:
    for run in runs:
        p = lambda s: os.path.join(out, f"{run}-{s}")
        if not os.path.exists(p("run.txt")):
            continue
        mem = [int(x) for x in open(p("mem.txt")).read().split() if x.isdigit()]
        w.write(f"== {run}\n")
        w.write("".join(l for l in open(p("run.txt")) if not l.startswith("{")))
        w.write("".join(l for l in open(p("serve.log")) if l.startswith(("Plan:", "Ready in", "Up to", "Made the", "There is", "Reading"))))
        w.write(f"card: {mem[0] if mem else '?'} MiB before the start, {max(mem) if mem else '?'} MiB at its most (nvidia-smi, every 2 s)\n")
        if os.path.exists(p("info.json")):
            i = json.load(open(p("info.json")))
            c = i.get("costs", {})
            keep = {"precision.kv": i.get("precision", {}).get("kv"), "limits.context_tokens": i.get("limits", {}).get("context_tokens"),
                    "limits.concurrency": i.get("limits", {}).get("concurrency"),
                    "costs.totals.kv_bytes_per_token": c.get("totals", {}).get("kv_bytes_per_token"),
                    "costs.totals.kv_bytes_at_context": c.get("totals", {}).get("kv_bytes_at_context"),
                    "costs.allocated": c.get("allocated"),
                    "memory": {k: v for k, v in i.get("memory", {}).items() if k.endswith("_bytes")}}
            w.write("/v1/glyd/info: " + json.dumps(keep) + "\n")
        if os.path.exists(p("stats.json")):
            s = json.load(open(p("stats.json")))
            w.write("/stats: " + json.dumps({k: s.get(k) for k in ("prompt_tokens", "prefix_hit_tokens", "preemptions", "swapped", "lost_blocks", "kv_host")}) + "\n")
        w.write("\n")
        for f in ("needle.jsonl", "pair.jsonl", "kv.jsonl"):
            if os.path.exists(p(f)):
                open(os.path.join(dest, f"{run}-{f}"), "w").write(open(p(f)).read())
print("\n".join(sorted(os.listdir(dest))))
