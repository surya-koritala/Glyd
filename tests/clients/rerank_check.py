"""Reranking, scores and classification against glyd serve of a small random reranker (scripts/ci_serve_embed.sh).

usage: rerank_check.py MODE URL DIR OUT
  rerank  the reranker in DIR: Jina's and TEI's shapes of /v1/rerank (and its other names), /score and /classify agree on every pair, the
          results ordered by score, top_n, a batch the same as each pair alone, the embedding routes and a chat refused in words; each pair's
          text and score written to OUT
  head    the same weights served as an embedding model (the mean of the rows read both ways, not normalised): the pair's text as the
          reranker's template lays it out, its vector through the Dense module's weights in DIR is the score OUT holds
"""
import json
import struct
import sys
import urllib.error
import urllib.request

QUERY = "what is the capital of france?"
DOCS = ["Paris is the capital of France.", "The quick brown fox.", "France's capital city is Paris, on the Seine.", "x", "Berlin is in Germany."]


def post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def laid_out(q, d):
    # (the template ci_serve_embed.sh gives the reranker)
    return f"query: {q}\n\npassage: {d}"


def close(a, b, tol=1e-5):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def rerank(url, out):
    st, j = post(url, "/v1/rerank", {"model": "m", "query": QUERY, "documents": DOCS})
    assert st == 200, j
    res = j["results"]
    assert sorted(r["index"] for r in res) == list(range(len(DOCS))), j
    assert all(res[i]["relevance_score"] >= res[i + 1]["relevance_score"] for i in range(len(res) - 1)), "highest first"
    assert all(r["document"]["text"] == DOCS[r["index"]] for r in res), j
    assert j["usage"]["prompt_tokens"] > 0, j
    by = {r["index"]: r["relevance_score"] for r in res}
    assert len(set(by.values())) > 1, f"the random reranker scores every document alike: {by}"
    for path in ["/rerank", "/v2/rerank", "/reranking", "/v1/reranking"]:
        st, k = post(url, path, {"query": QUERY, "documents": DOCS, "top_n": 2})
        assert st == 200 and [r["index"] for r in k["results"]] == [r["index"] for r in res[:2]], (path, k)
    # (TEI's shape: the list alone)
    st, tei = post(url, "/rerank", {"query": QUERY, "texts": DOCS, "return_text": True})
    assert st == 200 and isinstance(tei, list), tei
    assert all(close(t["score"], by[t["index"]]) and t["text"] == DOCS[t["index"]] for t in tei), tei
    # (vLLM's /score in the documents' order, and a pair alone the same as in the batch)
    st, s = post(url, "/score", {"text_1": QUERY, "text_2": DOCS})
    assert st == 200, s
    assert all(close(d["score"], by[d["index"]]) for d in s["data"]), (s, by)
    for i, d in enumerate(DOCS):
        st, one = post(url, "/v1/score", {"text_1": QUERY, "text_2": d})
        assert st == 200 and close(one["data"][0]["score"], by[i]), (i, one, by[i])
    # (/classify of the pair as messages, the template's roles)
    st, c = post(url, "/classify", {"messages": [{"role": "query", "content": QUERY}, {"role": "document", "content": DOCS[0]}]})
    assert st == 200 and c["data"][0]["num_classes"] == 1 and close(c["data"][0]["probs"][0], by[0]), (c, by[0])
    # (refused in words: vectors, text)
    st, e = post(url, "/v1/embeddings", {"input": "hi"})
    assert st == 400 and "is a reranker" in e["error"]["message"], e
    st, e = post(url, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
    assert st == 400 and "is a reranker" in e["error"]["message"], e
    json.dump([[laid_out(QUERY, d), by[i]] for i, d in enumerate(DOCS)], open(out, "w"))
    print(f"rerank: {len(DOCS)} documents, scores {[round(by[i], 5) for i in range(len(DOCS))]}, every route and shape agree")


def dense_weights(d):
    # (the Dense module's linear.weight [1, hidden], f32, as ci_serve_embed.sh writes it)
    b = open(f"{d}/2_Dense/model.safetensors", "rb").read()
    n = struct.unpack("<Q", b[:8])[0]
    h = json.loads(b[8 : 8 + n])
    s, e = h["linear.weight"]["data_offsets"]
    return list(struct.unpack(f"<{(e - s) // 4}f", b[8 + n + s : 8 + n + e]))


def head(url, d, out):
    w = dense_weights(d)
    pairs = json.load(open(out))
    worst = 0.0
    for text, score in pairs:
        st, j = post(url, "/v1/embeddings", {"input": text, "add_special_tokens": False})
        assert st == 200, j
        v = j["data"][0]["embedding"]
        assert len(v) == len(w), (len(v), len(w))
        want = sum(a * b for a, b in zip(w, v))
        worst = max(worst, abs(want - score))
        assert close(want, score, 1e-4), (text, want, score)
    print(f"head: {len(pairs)} pairs, the reranker's scores are its Dense module's of the pooled rows (largest difference {worst:.2e})")


if __name__ == "__main__":
    mode, url, d, out = sys.argv[1:5]
    {"rerank": lambda: rerank(url, out), "head": lambda: head(url, d, out)}[mode]()
