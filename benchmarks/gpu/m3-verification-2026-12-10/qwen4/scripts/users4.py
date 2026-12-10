"""users4.py PORT OUTDIR TAG: four different requests to a running `glyd serve --users 4`, greedy (temperature 0), thinking off: each alone, one after another,
then the four at once; each reply's tokens (log-probabilities on) compared with the same request's alone, place by place. OUTDIR/TAG-users4.json: every
request, reply and comparison. Standard library only."""
import json, sys, threading, time, urllib.request

port, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"
PROMPTS = [
    "Write four sentences about the sea.",
    "List the first fifteen prime numbers, separated by commas, and then say what the largest of them is.",
    "Explain in three sentences what a compiler does.",
    "Name five European capitals with their countries, one a line.",
]


def ask(prompt):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": 160, "temperature": 0, "seed": 1, "logprobs": True, "top_logprobs": 2,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        v = json.loads(r.read())
    t1 = time.time()
    c = v["choices"][0]
    toks = [(x["token"], x["logprob"], [(t["token"], t["logprob"]) for t in x.get("top_logprobs") or []]) for x in (c.get("logprobs") or {}).get("content") or []]
    return {"prompt": prompt, "start": t0, "end": t1, "seconds": round(t1 - t0, 2), "text": c["message"].get("content"), "finish": c.get("finish_reason"),
            "usage": v.get("usage"), "tokens": toks}


alone = []
for p in PROMPTS:
    r = ask(p)
    alone.append(r)
    print(f"[alone] {r['seconds']} s, {r['usage']['completion_tokens']} tokens, {r['finish']}: {r['text'][:100]!r}")

together = [None] * len(PROMPTS)


def one(i):
    together[i] = ask(PROMPTS[i])


threads = [threading.Thread(target=one, args=(i,)) for i in range(len(PROMPTS))]
t0 = time.time()
for t in threads:
    t.start()
for t in threads:
    t.join()
wall = time.time() - t0
overlap = min(r["end"] for r in together) > max(r["start"] for r in together)
print(f"[at once] the four in {wall:.2f} s; each began before any ended: {overlap}")

report = []
same_all = True
for a, b in zip(alone, together):
    n = 0
    for x, y in zip(a["tokens"], b["tokens"]):
        if x[0] != y[0]:
            break
        n += 1
    same = a["text"] == b["text"] and len(a["tokens"]) == len(b["tokens"])
    same_all &= same
    diffs = [abs(x[1] - y[1]) for x, y in zip(a["tokens"][:n], b["tokens"][:n])]
    rec = {"prompt": a["prompt"], "same_text": same, "alone_tokens": len(a["tokens"]), "together_tokens": len(b["tokens"]), "same_first_tokens": n,
           "largest_logprob_difference_over_shared": round(max(diffs), 4) if diffs else None}
    if not same and n < min(len(a["tokens"]), len(b["tokens"])):
        rec["first_difference"] = {"place": n, "alone": a["tokens"][n], "together": b["tokens"][n]}
    report.append(rec)
    print(f"[{a['prompt'][:40]!r}] same reply: {same}; same first {n} of {len(a['tokens'])}/{len(b['tokens'])} tokens; largest logprob difference {rec['largest_logprob_difference_over_shared']}"
          + (f"; parts at {n}: alone {a['tokens'][n][:2]} (top {a['tokens'][n][2]}), together {b['tokens'][n][:2]} (top {b['tokens'][n][2]})" if "first_difference" in rec else ""))
    print(f"    together: {b['seconds']} s, {b['finish']}: {b['text'][:100]!r}")
strip = lambda r: {k: v for k, v in r.items() if k != "tokens"} | {"tokens": [t[:2] for t in r["tokens"]]}
json.dump({"alone": [strip(r) for r in alone], "together": [strip(r) for r in together], "wall_together_s": round(wall, 2), "overlap": overlap, "compare": report},
          open(f"{out}/{tag}-users4.json", "w"), indent=1, ensure_ascii=False)
print(f"all four the same as alone: {same_all}")
