"""Embeddings through the clients against glyd serve of a small random embedding model (scripts/ci_serve_embed.sh).

usage: embed_check.py MODE URL [WINDOW]
  clients    the mean, normalised: OpenAI's client (its default base64 and float), Ollama's client (embed and the older embeddings), Cohere's
             /v2/embed as vLLM serves it (float and base64),
             a batch against each input alone, the same input twice, a request for text refused in words
  in-order   the first token's row of a model that reads its tokens in order: inputs that begin with the same token have one vector
  both-ways  the first token's row of a model whose config says is_causal false: the tokens after the first change its vector
  window     a model whose layers all have a sliding window of WINDOW tokens, inputs longer than the window and a pass: the vector is that of the input's
             end alone
  images     a model with an image tower: an image's vector by /v2/embed's `images` and `inputs` and by vLLM's chat form of /v1/embeddings, its tokens
             counted, an image beside a text, a batch against each input alone, an input too long for its image refused in words
"""
import base64
import json
import math
import struct
import sys
import urllib.error
import urllib.request

from image_check import png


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
    # (this model has no image tower: an image is refused in words)
    st, b = post(url, "/v2/embed", {"model": "m", "images": ["data:image/png;base64,AAAA"]})
    assert st == 400 and "reads text alone" in json.dumps(b), b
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


def window(url, width):
    # (four layers with a window of `width` tokens: the last token's row reads the 4 (width - 1) tokens before it and no more, and the rotary goes by how far
    # apart two tokens are, so an input's vector is that of its last 400 tokens alone but for rounding)
    assert 4 * (width - 1) < 400, width
    with urllib.request.urlopen(url + "/v1/glyd/info", timeout=60) as r:
        info = r.read().decode()
    a_pass = int(info.split('"prefill_chunk_tokens":')[1].split(",")[0].split("}")[0])
    past = width + a_pass
    lengths = [500, a_pass, past, past + 40, past + 200, past + 1000, 8000]
    assert past + 1000 < 8000, f"a pass of {a_pass} tokens: no input of this check is longer than the window and a pass"
    ids = [3 + (i * 7919 + 11) % 4000 for i in range(8000)]
    whole = [vectors(url, [ids[:n]])[0] for n in lengths]
    end = [vectors(url, [ids[n - 400 : n]])[0] for n in lengths]
    # (each is divided by its length: the product is the cosine)
    cos = [sum(x * y for x, y in zip(a, b)) for a, b in zip(whole, end)]
    said = ", ".join(f"{n} tokens {c:.5f}" for n, c in zip(lengths, cos))
    assert min(cos) > 0.999, f"an input's vector is not that of its end, which is all its last token reads: {said}"
    # (two inputs' vectors are not alike, or nothing was compared)
    apart = max(sum(x * y for x, y in zip(end[i], end[j])) for i in range(len(end)) for j in range(i))
    assert apart < 0.99, f"the vectors of two inputs are alike: {apart:.5f}"
    # (and a window there is: the vector of the input's last 40 tokens, fewer than the window, is another)
    short = sum(x * y for x, y in zip(whole[0], vectors(url, [ids[460:500]])[0]))
    assert short < 0.99, f"the last 40 tokens alone give the vector of 500: {short:.5f}"
    print(f"ok   a window of {width} tokens and a pass of {a_pass}: the cosine of an input's vector and its end's, {said}; of two inputs' at most {apart:.5f}")


def images(url):
    # (the small model's longest side is 224 pixels, a token a block of 28: tests/clients/image_check.py's wide picture is 8 x 6 blocks, its tall one 3 x 8)
    sizes = {"wide": (320, 230), "tall": (150, 420), "other": (320, 230)}
    data = {n: "data:image/png;base64," + base64.b64encode(png(w, h, dark=n == "other")).decode() for n, (w, h) in sizes.items()}

    def tokens(name):
        w, h = sizes[name]
        r = max(w / 224, h / 224, 1.0)
        return (math.floor(w / r) - 1) // 28 + 1, (math.floor(h / r) - 1) // 28 + 1

    def embed(**body):
        st, b = post(url, "/v2/embed", {"model": "m", "embedding_types": ["float"], **body})
        assert st == 200, b
        return b["embeddings"]["float"], b["meta"]["billed_units"]

    def image(name):
        return {"type": "image_url", "image_url": {"url": data[name]}}

    alone = {}
    for n in data:
        [v], units = embed(images=[data[n]])
        cols, rows = tokens(n)
        assert units["image_tokens"] == cols * rows, (n, units, cols, rows)
        # (a mark ends each row of an image's tokens)
        assert units["input_tokens"] == rows, (n, units, rows)
        assert abs(math.sqrt(sum(x * x for x in v)) - 1.0) < 1e-4, "normalised"
        alone[n] = v
    assert alone["wide"] == embed(images=[data["wide"]])[0][0], "the same image twice is the same vector"
    assert not close(alone["wide"], alone["other"], 1e-3) and not close(alone["wide"], alone["tall"], 1e-3), "different images, different vectors"
    # (a batch of images, and of texts and images together, is each input alone)
    together, units = embed(images=[data[n] for n in data])
    assert together == [alone[n] for n in data], "a batch's vectors are each image's alone"
    assert units["image_tokens"] == sum(a * b for a, b in map(tokens, data)), units
    text = {"type": "text", "text": "a red disc and a blue square"}
    mixed = [{"content": [image("wide")]}, {"content": [text]}, {"content": [image("wide"), text]}, {"content": [image("wide"), image("tall"), text]}]
    got, _ = embed(inputs=mixed)
    assert got[0] == alone["wide"], "an input of an image part alone is that image"
    assert all(not close(got[i], got[j], 1e-3) for i in range(4) for j in range(i)), "an image, a text, both and two images: four vectors"
    for i, x in enumerate(mixed):
        assert embed(inputs=[x])[0][0] == got[i], f"input {i} alone"
    # (a prompt's name puts it before the image, as a system message)
    assert not close(embed(inputs=[mixed[2]], input_type="query")[0][0], embed(inputs=[mixed[2]], input_type="document")[0][0], 1e-3), "two prompts"
    # (vLLM's chat form: one conversation, one vector)
    chat = {"model": "m", "messages": [{"role": "user", "content": [image("wide"), text]}], "encoding_format": "float"}
    st, b = post(url, "/v1/embeddings", chat)
    cols, rows = tokens("wide")
    assert st == 200 and b["data"][0]["embedding"] == got[2] and b["usage"]["prompt_tokens"] > (cols + 1) * rows, b
    st, b = post(url, "/pooling", {k: v for k, v in chat.items() if k != "encoding_format"})
    assert st == 200 and close(b["data"][0]["data"], got[2], 1e-6), b
    # (texts are served as by any embedding model, and an input cut to fewer tokens than its image has is refused, not cut)
    assert len(vectors(url, ["hello there", "x"])) == 2
    st, b = post(url, "/v2/embed", {"model": "m", "images": [data["wide"]], "max_tokens": 10})
    assert st == 400 and "an image is not" in json.dumps(b), b
    st, b = post(url, "/v2/embed", {"model": "m", "images": ["data:image/png;base64,AAAA"]})
    assert st == 400, b
    print(f"ok   images: {len(data)} pictures alone, in a batch, beside a text and as a chat, {len(alone['wide'])} dimensions")


def main():
    mode, url = sys.argv[1], sys.argv[2].rstrip("/")
    if mode == "clients":
        clients(url)
    elif mode == "in-order":
        first_token(url, False)
    elif mode == "both-ways":
        first_token(url, True)
    elif mode == "window":
        window(url, int(sys.argv[3]))
    elif mode == "images":
        images(url)
    else:
        sys.exit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
