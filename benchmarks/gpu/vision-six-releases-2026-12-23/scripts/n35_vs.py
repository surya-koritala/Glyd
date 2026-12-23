#!/usr/bin/env python3
"""glyd serve's vectors on /v2/embed against the reference's (n35_ref.py): the count of tokens, the cosine to the f32 and bf16 vectors, and the scores to the
query. usage: n35_vs.py URL REF.json"""
import base64, json, math, sys, urllib.request

url, ref = sys.argv[1].rstrip("/"), json.load(open(sys.argv[2]))


def post(path, body):
    r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f:
        return json.load(f)


def cos(a, b):
    return sum(x * y for x, y in zip(a, b)) / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def data(p):
    return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()


mine, ok, low = {}, True, 1.0
for n, r in ref.items():
    parts = [{"type": "image_url", "image_url": {"url": data(p)}} for p in r["images"]]
    if r["text"] is not None:
        parts.append({"type": "text", "text": r["text"]})
    a = post("/v2/embed", {"model": "m", "input_type": "query" if n == "query" else "document", "inputs": [{"content": parts}], "embedding_types": ["float"]})
    v, u = a["embeddings"]["float"][0], a["meta"]["billed_units"]
    mine[n] = v
    tokens = u["input_tokens"] + u["image_tokens"]
    c32, c16, own = cos(v, r["f32"]), cos(v, r["bf16"]), cos(r["bf16"], r["f32"])
    same = tokens == len(r["ids"])
    ok &= same
    low = min(low, c32)
    print(f"{n}: {tokens} tokens ({u['image_tokens']} an image's), the reference {len(r['ids'])}{'' if same else ' DIFFERENT'}; cosine to f32 {c32:.6f}, to bf16 {c16:.6f}; the class's bf16 to f32 {own:.6f}")
for n in mine:
    print(f"{n} to the query: glyd {cos(mine['query'], mine[n]):.6f}, f32 {cos(ref['query']['f32'], ref[n]['f32']):.6f}, bf16 {cos(ref['query']['bf16'], ref[n]['bf16']):.6f}")
print("VS", "ok" if ok else "TOKENS DIFFER", f"lowest cosine to f32 {low:.6f}")
