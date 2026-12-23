#!/usr/bin/env python3
"""The engine's own greedy replies to pages, each token with its 20 likeliest: OUT.json, for uocr_ref.py to score.
usage: say.py URL OUT.json N 'ASK|IMAGE[,IMAGE...]'...   (images joined by a comma are one request's pages; a trailing :own writes each page's place in the text
itself, <PAGE><image>, as Unlimited OCR 2's readers do)"""
import base64, json, sys, urllib.request
url, out, n, sets = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=900))
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: {e.code} {e.read().decode()[:600]}")
model = json.load(urllib.request.urlopen(url + "/v1/models"))["data"][0]["id"]
res = {}
for s in sets:
    own = s.endswith(":own")
    ask, paths = s.removesuffix(":own").split("|")
    paths = paths.split(",")
    parts = []
    for p in paths:
        kind = "jpeg" if p.endswith("jpg") else "png"
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/{kind};base64," + base64.b64encode(open(p, "rb").read()).decode()}})
    text = ("<PAGE><image>" * len(paths) if own else "") + ask
    x = post("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": parts + [{"type": "text", "text": text}]}], "temperature": 0, "seed": 1,
             "max_tokens": n, "skip_special_tokens": False, "logprobs": True, "top_logprobs": 20, "return_token_ids": True, "return_tokens_as_token_ids": True})
    c = x["choices"][0]
    steps = [[[int(t["token"].removeprefix("token_id:")), round(t["logprob"], 5)] for t in e["top_logprobs"]] for e in c["logprobs"]["content"]]
    res[s] = {"ask": ask, "paths": paths, "own": own, "prompt_ids": x["prompt_token_ids"], "ids": c["token_ids"], "steps": steps, "text": c["message"]["content"], "finish": c["finish_reason"]}
    print(f"{s}: prompt {len(x['prompt_token_ids'])} tokens, reply {len(c['token_ids'])} ({c['finish_reason']}): {c['message']['content'][:240]!r}", flush=True)
    json.dump(res, open(out, "w"))
