#!/usr/bin/env python3
"""The engine's replies through `glyd serve` beside gen_ref.py's: the prompt's tokens counted the same, and how far the greedy replies are one text.
usage: serve_vs.py URL REF.json"""
import base64, json, sys, urllib.request
url, ref = sys.argv[1], json.load(open(sys.argv[2]))
def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
def common(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n
bad = 0
for p, r in ref["replies"].items():
    kind = "jpeg" if p.endswith("jpg") else "png"
    data = f"data:image/{kind};base64," + base64.b64encode(open(p, "rb").read()).decode()
    m = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data}}, {"type": "text", "text": r["ask"]}]}]
    x = post("/v1/chat/completions", {"model": model, "messages": m, "temperature": 0, "max_tokens": r["n"], "skip_special_tokens": False, "seed": 1})
    msg = x["choices"][0]["message"]
    ours = (msg.get("reasoning_content") or msg.get("reasoning") or "") + (msg.get("content") or "")
    same = x["usage"]["prompt_tokens"] == r["prompt_tokens"]
    bad += not same
    a, b = r["bf16"]["text"], r["f32"]["text"]
    print(f"{p}: prompt {x['usage']['prompt_tokens']} tokens ({'the same' if same else 'transformers: ' + str(r['prompt_tokens'])}); reply {x['usage']['completion_tokens']} tokens, "
          f"{len(ours)} characters: the first {common(ours, b)} are transformers' f32 reply's ({len(b)}), the first {common(ours, a)} its bf16 reply's ({len(a)}); bf16 and f32 agree for {common(a, b)}")
    print("   engine:", repr(ours[:300]))
    print("   f32:   ", repr(b[:300]))
sys.exit(bad)
