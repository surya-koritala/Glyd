# The log-probabilities llama.cpp's server gives for the next token after each prefix of each sequence: for a line of ids, its last T tokens are the given
# ones, and row r is asked with the line's first (len - T + r) ids as the prompt (token ids, nothing added), one token made, the K likeliest tokens'
# log-probabilities of the whole softmax returned (n_probs, before any sampler). Nothing is kept between requests (cache_prompt false).
# Writes OUT/ll-I.ids (int32 [T, K]) and OUT/ll-I.lp (float32 [T, K]). usage: llama_rows.py URL SEQS T OUT K
import sys, json, struct, urllib.request
url, seqs, T, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
def post(path, body):
    r = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())
lines = [[int(x) for x in l.split(",")] for l in open(seqs).read().split("\n") if l.strip()]
rows = 0
for i, ids in enumerate(lines):
    fi, fl = open("%s/ll-%d.ids" % (out, i), "wb"), open("%s/ll-%d.lp" % (out, i), "wb")
    for r in range(T):
        p = ids[:len(ids) - T + r]
        a = post("/completion", {"prompt": p, "n_predict": 1, "n_probs": K, "temperature": 0, "cache_prompt": False, "post_sampling_probs": False, "seed": 0})
        assert a["tokens_evaluated"] == len(p), (a["tokens_evaluated"], len(p))
        top = a["completion_probabilities"][0]["top_logprobs"]
        assert len(top) == K, len(top)
        fi.write(struct.pack("<%di" % K, *[t["id"] for t in top])); fl.write(struct.pack("<%df" % K, *[t["logprob"] for t in top]))
        rows += 1
print("%d sequences, %d rows, the %d likeliest of each; every prompt's count of tokens evaluated is its count of ids" % (len(lines), rows, K))
