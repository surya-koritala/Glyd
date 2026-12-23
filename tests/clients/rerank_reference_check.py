"""A reranker served by glyd against the scores its reference implementation gave, recorded once in a fixture (tests/clients/reference/).

usage: rerank_reference_check.py URL FIXTURE

The fixture names the release and its revision, says how its scores were made ("how"), the bound ("bound": the largest difference of a raw score taken)
and its queries, each with its documents, the reference's token count of each pair and its raw score. Checked here, through glyd's routes:
  - each query's documents on /v1/rerank, the scores raw: each within the bound of the reference's, and the documents in the reference's order;
  - the same order and count of tokens on /v1/score, and a pair alone the score it has among the others.
Prints each score beside the reference's and the largest difference; exits 1 past the bound or out of order.
"""
import json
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


def order(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def main():
    url, path = sys.argv[1].rstrip("/"), sys.argv[2]
    fx = json.load(open(path))
    bound = fx["bound"]["score_within"]
    print(f"{fx['release']} at {fx['revision'][:10]}: {len(fx['queries'])} queries, bound {bound} of a raw score")
    worst, bad = 0.0, 0
    for n, q in enumerate(fx["queries"]):
        docs, ref = q["documents"], q["scores"]
        st, j = post(url, "/v1/rerank", {"model": "m", "query": q["query"], "documents": docs, "use_activation": False})
        assert st == 200, j
        got = {r["index"]: r["relevance_score"] for r in j["results"]}
        assert sorted(got) == list(range(len(docs))), j
        same = [r["index"] for r in j["results"]] == order(ref)
        used = j["usage"]["prompt_tokens"]
        far = max(abs(got[i] - ref[i]) for i in range(len(docs)))
        worst = max(worst, far)
        ok = same and far <= bound and used == sum(q["tokens"])
        bad += not ok
        said = "  ".join(f"{got[i]:.4f} ({ref[i]:.4f})" for i in range(len(docs)))
        print(f"  {n} tokens {used} (reference {sum(q['tokens'])}), order {'the same' if same else 'ANOTHER'}: {said}  {'ok' if ok else 'FAIL'}")
        st, s = post(url, "/v1/score", {"model": "m", "text_1": q["query"], "text_2": docs, "use_activation": False})
        assert st == 200, s
        if any(abs(d["score"] - got[d["index"]]) > 1e-5 for d in s["data"]):
            bad += 1
            print(f"  {n} /v1/score differs from /v1/rerank: {s['data']}  FAIL")
        st, one = post(url, "/v1/score", {"model": "m", "text_1": q["query"], "text_2": docs[0], "use_activation": False})
        assert st == 200, one
        if abs(one["data"][0]["score"] - got[0]) > 1e-5:
            bad += 1
            print(f"  {n} the first pair alone: {one['data'][0]['score']}, among the others {got[0]}  FAIL")
    st, b = post(url, "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
    if st != 400:
        bad += 1
        print(f"  a request for text: {st} {b}  FAIL")
    print(f"largest difference {worst:.6f}; {'PASS' if not bad else f'{bad} FAILED'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
