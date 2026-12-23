#!/usr/bin/env python3
"""The engine's scores of each token of its greedy reply through `glyd serve` beside steps_ref.py's, up to and at the first token it chose otherwise: the difference
in log-probability of each token among the reference's five best that the engine's five hold too.   usage: steps_vs.py URL STEPS.json"""
import base64, json, sys, urllib.request
url, ref = sys.argv[1], json.load(open(sys.argv[2]))
def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
def far(a, b):
    b = dict(map(tuple, b))
    return [abs(v - b[t]) for t, v in a[:5] if t in b]
for p, r in ref.items():
    kind = "jpeg" if p.endswith("jpg") else "png"
    data = f"data:image/{kind};base64," + base64.b64encode(open(p, "rb").read()).decode()
    m = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}}, {"type": "text", "text": r["ask"]}]}]
    x = post("/v1/chat/completions", {"model": model, "messages": m, "temperature": 0, "max_tokens": len(r["tokens"]), "skip_special_tokens": False, "seed": 1, "logprobs": True, "top_logprobs": 20})
    steps = x["choices"][0]["logprobs"]["content"]
    ours, theirs, at = [], [], None
    for i, s in enumerate(steps):
        if i >= len(r["tokens"]):
            break
        top = [[t["token"], t["logprob"]] for t in s["top_logprobs"]]
        ours += far(r["f32"][i], top)
        theirs += far(r["f32"][i], r["bf16"][i])
        if s["token"] != r["tokens"][i]:
            at = i
            break
    say = lambda v: f"mean {sum(v) / max(len(v), 1):.4f}, largest {max(v, default=0):.4f}"
    print(f"{p}: {i if at is not None else i + 1} of {len(r['tokens'])} tokens the same; the engine from f32: {say(ours)}; the class in bf16 from f32: {say(theirs)} ({len(ours)} and {len(theirs)} scores)")
    if at is not None:
        print("   there: engine", [[t["token"], round(t["logprob"], 3)] for t in steps[at]["top_logprobs"][:3]], "f32", r["f32"][at][:3], "bf16", r["bf16"][at][:3])
