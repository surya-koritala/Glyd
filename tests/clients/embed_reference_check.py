"""An embedding release served by glyd against the vectors its reference implementation gave, recorded once in a fixture (tests/clients/reference/).

usage: embed_reference_check.py URL FIXTURE

The fixture names the release and its revision, says how its vectors were made ("how"), the bound ("bound": the lowest cosine taken) and its inputs:
each an input_type (the name of the release's prompt put before the text; null: none), the text, the reference's token count and its vector (little-endian
f16, base64). Checked here, through glyd's routes:
  - each input alone on /v1/embeddings (input_type as the fixture says): cosine to the reference at least the bound, the same token count;
  - the inputs of each input_type in one request: each vector the one it had alone, within the bound (a batch shares a GPU pass, whose products sum by its rows);
  - an input with no input_type through Ollama's /api/embed: the same vector;
  - each input through Cohere's /v2/embed (where the server has it): the same vector and token count;
  - the vector's width the reference's, and a request for text refused in words.
Prints each input's cosine and the lowest; exits 1 past the bound.
"""
import base64
import json
import math
import struct
import sys
import urllib.error
import urllib.request


def post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def f16(b64):
    raw = base64.b64decode(b64)
    return list(struct.unpack("<%de" % (len(raw) // 2), raw))


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / math.sqrt(sum(x * x for x in a) * sum(y * y for y in b))


def embed(url, texts, input_type):
    body = {"model": "m", "input": texts, "encoding_format": "float"}
    if input_type is not None:
        body["input_type"] = input_type
    st, b = post(url, "/v1/embeddings", body)
    assert st == 200, b
    return [d["embedding"] for d in sorted(b["data"], key=lambda d: d["index"])], b["usage"]["prompt_tokens"]


def main():
    url, path = sys.argv[1].rstrip("/"), sys.argv[2]
    fx = json.load(open(path))
    bound = fx["bound"]["cosine_at_least"]
    print(f"{fx['release']} at {fx['revision'][:10]}: {len(fx['inputs'])} inputs, bound cosine >= {bound}")
    alone, worst, bad = [], 1.0, 0
    for i, x in enumerate(fx["inputs"]):
        (v,), used = embed(url, [x["text"]], x["input_type"])
        ref = f16(x["vector_f16"])
        assert len(v) == len(ref), f"input {i}: {len(v)} dimensions, the reference {len(ref)}"
        c = cosine(v, ref)
        worst = min(worst, c)
        ok = c >= bound and used == x["tokens"]
        bad += not ok
        print(f"  {i} {x['input_type'] or '-':8} tokens {used:4} (reference {x['tokens']:4})  cosine {c:.6f}  {'ok' if ok else 'FAIL'}")
        alone.append(v)
    # (a batch of each input_type: each vector the one it had alone)
    for t in sorted({x["input_type"] or "" for x in fx["inputs"]}):
        idx = [i for i, x in enumerate(fx["inputs"]) if (x["input_type"] or "") == t]
        vs, _ = embed(url, [fx["inputs"][i]["text"] for i in idx], t or None)
        for i, v in zip(idx, vs):
            # (a batch's inputs share a GPU pass, whose products sum by the pass's rows: each vector its alone within those sums)
            c = cosine(v, alone[i])
            if c < bound:
                bad += 1
                print(f"  {i} in a batch of {len(idx)}: cosine {c} to alone  FAIL")
    # (Ollama's route, no prompt: the same vector)
    for i, x in enumerate(fx["inputs"]):
        if x["input_type"] is None:
            st, b = post(url, "/api/embed", {"model": "m", "input": x["text"]})
            assert st == 200, b
            c = cosine(b["embeddings"][0], alone[i])
            if c < 1 - 1e-6:
                bad += 1
                print(f"  {i} through /api/embed: cosine {c} to /v1/embeddings'  FAIL")
    # (Cohere's /v2/embed, where the server has it: texts of one input_type, the named prompt rendered by the model's template; the same vectors)
    st, _ = post(url, "/v2/embed", {"model": "m", "texts": ["x"]})
    if st != 501:
        for i, x in enumerate(fx["inputs"]):
            body = {"model": "m", "texts": [x["text"]], "embedding_types": ["float"]}
            if x["input_type"] is not None:
                body["input_type"] = x["input_type"]
            st, b = post(url, "/v2/embed", body)
            assert st == 200, b
            c = cosine(b["embeddings"]["float"][0], alone[i])
            used = b["meta"]["billed_units"]["input_tokens"]
            if c < 1 - 1e-6 or used != x["tokens"]:
                bad += 1
                print(f"  {i} through /v2/embed: cosine {c} to /v1/embeddings', {used} tokens  FAIL")
    st, b = post(url, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    if not (st == 400 and "embedding model" in json.dumps(b)):
        bad += 1
        print(f"  a request for text: {st} {b}  FAIL")
    print(f"lowest cosine {worst:.6f}; {'PASS' if not bad else f'{bad} FAILED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
