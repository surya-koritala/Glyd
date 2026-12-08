# The two engines greedy replies on the same token ids: per prompt, how many tokens agree from the first, and where they part, each engines own
# margin there (its top logprob less its second): a near tie that bf16 arithmetic can take either way, or a difference of the models.
import json, sys
g, v = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
out, same_all = [], 0
for a, b in zip(g["rows"], v["rows"]):
    assert a["prompt_ids"] == b["prompt_ids"]
    n = 0
    while n < min(len(a["ids"]), len(b["ids"])) and a["ids"][n] == b["ids"][n]:
        n += 1
    row = {"prompt": a["prompt"], "prompt_tokens": len(a["prompt_ids"]), "agree": n, "of": len(a["ids"])}
    if n < len(a["ids"]):
        def margin(top, i):
            t = top[i] if top and i < len(top) else None
            if not t: return None
            vals = sorted(t.values(), reverse=True)
            return round(vals[0] - vals[1], 4) if len(vals) > 1 else None
        row.update({"glyd": a["ids"][n], "vllm": b["ids"][n], "glyd_margin": margin(a["top"], n), "vllm_margin": margin(b["top"], n)})
    else:
        same_all += 1
    out.append(row)
print(json.dumps({"identical": same_all, "prompts": len(out), "rows": out}, indent=1))
