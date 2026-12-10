#!/usr/bin/env python3
"""The record's files from a run's out/ directory: each level's result without its 192 rows of log-probabilities (the full results, from which the cards
are computed, are 310 KB each: over the record's size for a file), the cards as written, each server's start lines, the card's memory at its most.

    summarize.py OUT DEST   (OUT: the run's out/; DEST: the record's directory for these files)
"""
import json
import os
import sys

out, dest = sys.argv[1], sys.argv[2]
tag = "granite-4.2-3b"
os.makedirs(dest, exist_ok=True)
rows = []
for lv in ["penguin", "penguin-again", "kestrel", "linnet", "wren"]:
    f = os.path.join(out, f"q-{tag}-{lv}.json")
    if not os.path.exists(f):
        continue
    d = json.load(open(f))
    small = {k: d[k] for k in ("schema", "recorded_unix", "machine", "model", "versions", "server", "config")}
    small["next_token"] = {t: {"prefixes": v["prefixes"], "top": v["top"]} for t, v in d["next_token"].items()}
    small["tasks"] = {t: {"n": v["n"], "correct": v["correct"], "accuracy": v["accuracy"],
                          "items": [[i["id"], i["want"], i["got"], i["ok"]] for i in v["items"]]} for t, v in d["tasks"].items()}
    json.dump(small, open(os.path.join(dest, f"result-{lv}.json"), "w"), indent=1)
    mem = [int(x) for x in open(os.path.join(out, f"mem-{tag}-{lv}.txt")).read().split() if x.isdigit()]
    log = open(os.path.join(out, f"serve-{tag}-{lv}.log")).read().splitlines()
    rows.append((lv, max(mem) if mem else None, [l for l in log if l.startswith(("Plan:", "Ready in", "granite"))]))
for lv in ["kestrel", "linnet", "wren", "penguin-again"]:
    f = os.path.join(out, f"card-{tag}-{lv}.json")
    if os.path.exists(f):
        open(os.path.join(dest, f"card-{lv}.json"), "w").write(open(f).read())
# (llama.cpp on the release's own GGUF files, measured by the same suite: llamacpp.sh)
for fmt in ["bf16", "Q6_K", "Q4_K_M"]:
    if os.path.exists(os.path.join(out, f"card-llamacpp-{fmt}.json")):
        open(os.path.join(dest, f"card-llamacpp-{fmt}.json"), "w").write(open(os.path.join(out, f"card-llamacpp-{fmt}.json")).read())
    f = os.path.join(out, f"q-llamacpp-{fmt}.json")
    if os.path.exists(f):
        d = json.load(open(f))
        small = {k: d[k] for k in ("schema", "recorded_unix", "machine", "model", "versions", "server", "config")}
        small["next_token"] = {t: {"prefixes": v["prefixes"], "top": v["top"]} for t, v in d["next_token"].items()}
        small["tasks"] = {t: {"n": v["n"], "correct": v["correct"], "accuracy": v["accuracy"],
                              "items": [[i["id"], i["want"], i["got"], i["ok"]] for i in v["items"]]} for t, v in d["tasks"].items()}
        json.dump(small, open(os.path.join(dest, f"result-llamacpp-{fmt}.json"), "w"), indent=1)
with open(os.path.join(dest, "servers.txt"), "w") as w:
    for lv, most, lines in rows:
        w.write(f"== {lv}: the card's memory at its most {most} MiB (nvidia-smi, every 2 s)\n")
        w.write("\n".join(lines) + "\n")
# (the times of the pull, the packs and the suites: the long-context runs' lines of the same file are theirs)
with open(os.path.join(dest, "times.txt"), "w") as w:
    w.writelines(l for l in open(os.path.join(out, "times.txt")) if tag in l)
if os.path.exists(os.path.join(out, f"table-{tag}.md")):
    # (the table as `quality --table` printed it, without the container's banner)
    open(os.path.join(dest, "table.md"), "w").writelines(l for l in open(os.path.join(out, f"table-{tag}.md")) if l.startswith(("|", "(tasks")))
print("\n".join(sorted(os.listdir(dest))))
