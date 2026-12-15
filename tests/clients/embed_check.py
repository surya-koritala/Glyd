"""Embeddings through the clients against glyd serve of a small random embedding model (scripts/ci_serve_embed.sh).

usage: embed_check.py MODE URL
  clients    the mean, normalised: OpenAI's client (its default base64 and float), Ollama's client (embed and the older embeddings), Cohere's
             /v2/embed as vLLM serves it (float and base64),
             a batch against each input alone, the same input twice, a request for text refused in words
  in-order   the first token's row of a model that reads its tokens in order: inputs that begin with the same token have one vector
  both-ways  the first token's row of a model whose config says is_causal false: the tokens after the first change its vector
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
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def vectors(url, texts):
    st, b = post(url, "/v1/embeddings", {"model": "m", "input": texts, "encoding_format": "float"})
    assert st == 200, b
    return [d["embedding"] for d in sorted(b["data"], key=lambda d: d["index"])]


def close(a, b, tol):
    return len(a) == len(b) and max(abs(x - y) for x, y in zip(a, b)) <= tol


def clients(url):
    from openai import OpenAI
    import ollama

    texts = ["hello there", "a different sentence, longer than the first one", "x"]
    oc = OpenAI(base_url=url + "/v1", api_key="none")
    got = oc.embeddings.create(model="m", input=texts)
    sdk = [d.embedding for d in got.data]
    assert got.usage.prompt_tokens > 0 and len(sdk) == 3, got
    width = len(sdk[0])
    assert width > 0 and all(len(v) == width for v in sdk)
    for v in sdk:
        assert abs(math.sqrt(sum(x * x for x in v)) - 1.0) < 1e-4, "normalised"
    floats = [d.embedding for d in oc.embeddings.create(model="m", input=texts, encoding_format="float").data]
    assert all(close(a, b, 1e-6) for a, b in zip(sdk, floats)), "base64 and float are the same values"
    # (a batch is each input alone; the same input twice is the same vector)
    for t, v in zip(texts, floats):
        assert close(vectors(url, [t])[0], v, 1e-6), t
    assert vectors(url, ["hello there"])[0] == vectors(url, ["hello there"])[0]
    assert not close(floats[0], floats[1], 1e-3), "different inputs, different vectors"
    # (Ollama's client: /api/embed normalises, as the model does here; the older /api/embeddings is the model's own)
    o = ollama.Client(host=url)
    e = o.embed(model="m", input=texts)
    assert all(close(a, b, 1e-6) for a, b in zip(e.embeddings, floats)) and e.prompt_eval_count > 0, e
    old = o.embeddings(model="m", prompt=texts[0])
    assert close(list(old.embedding), floats[0], 1e-6)
    # (Cohere's /v2/embed as vLLM serves it: the same vectors, float and base64)
    st, b = post(url, "/v2/embed", {"model": "m", "texts": texts, "embedding_types": ["float", "base64"]})
    assert st == 200 and b["response_type"] == "embeddings_by_type" and b["texts"] == texts, b
    assert all(close(a, v, 1e-6) for a, v in zip(b["embeddings"]["float"], floats)), "/v2/embed's vectors are /v1/embeddings'"
    raw = base64.b64decode(b["embeddings"]["base64"][0])
    assert close(list(struct.unpack("<%df" % (len(raw) // 4), raw)), floats[0], 1e-6), "/v2/embed's base64"
    # (a request for text is refused in words)
    st, b = post(url, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    assert st == 400 and "embedding model" in b["error"]["message"], b
    st, b = post(url, "/api/generate", {"model": "m", "prompt": "hi", "stream": False})
    assert st == 400 and "embedding model" in b["error"], b
    st, b = post(url, "/api/show", {})
    assert st == 200 and b["capabilities"] == ["embedding"], b
    print(f"ok   clients: {len(texts)} inputs of {width} dimensions through OpenAI's and Ollama's clients and /v2/embed")


def first_token(url, both):
    a, b = vectors(url, ["ab", "ac"])
    same = a == b
    if both:
        assert not same, "a model that reads both ways: the first token's row reads the tokens after it"
    else:
        assert same, "a model that reads in order: the first token's row reads itself alone"
    print(f"ok   {'both ways' if both else 'in order'}: the first token's vectors of 'ab' and 'ac' {'differ' if both else 'are one'}")


def main():
    mode, url = sys.argv[1], sys.argv[2].rstrip("/")
    if mode == "clients":
        clients(url)
    elif mode == "in-order":
        first_token(url, False)
    elif mode == "both-ways":
        first_token(url, True)
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
