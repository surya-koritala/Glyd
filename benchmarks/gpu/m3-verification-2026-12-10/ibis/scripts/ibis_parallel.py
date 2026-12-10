"""ibis_parallel.py URL OUT TAG: tests/test_parallel.py's four prompts (300 tokens at most, temperature 0, as the test asks), each alone one after another,
then the four at once; each reply's tokens (log-probabilities on) against the same prompt's alone, place by place. OUT/TAG.json. Standard library only."""
import json, sys, threading, time, urllib.request

url, out, tag = sys.argv[1], sys.argv[2], sys.argv[3]
PROMPTS = ["Count from 1 to 60, separated by spaces.", "List the letters of the English alphabet from A to Z, separated by spaces.",
           "Count down from 50 to 1, separated by spaces.", "Write the word banana 40 times, separated by spaces."]


def ask(p):
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0, "logprobs": True, "top_logprobs": 2}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=900) as r:
        v = json.load(r)
    c = v["choices"][0]
    toks = [(x["token"], x["logprob"], [(t["token"], t["logprob"]) for t in x.get("top_logprobs") or []]) for x in (c.get("logprobs") or {}).get("content") or []]
    return {"prompt": p, "start": t0, "end": time.time(), "text": c["message"].get("content"), "finish": c.get("finish_reason"), "tokens": toks}


alone = [ask(p) for p in PROMPTS]
together = [None] * 4
th = [threading.Thread(target=lambda i=i: together.__setitem__(i, ask(PROMPTS[i]))) for i in range(4)]
[t.start() for t in th]
[t.join() for t in th]
rep = []
for a, b in zip(alone, together):
    n = 0
    for x, y in zip(a["tokens"], b["tokens"]):
        if x[0] != y[0]:
            break
        n += 1
    same = a["text"] == b["text"]
    d = {"prompt": a["prompt"], "same": same, "tokens": [len(a["tokens"]), len(b["tokens"])], "same_first": n,
         "words": [len((a["text"] or "").split()), len((b["text"] or "").split())]}
    if not same and n < min(len(a["tokens"]), len(b["tokens"])):
        d["parts"] = {"alone": a["tokens"][n], "together": b["tokens"][n]}
    if not same:
        d["alone_text"], d["together_text"] = a["text"], b["text"]
    rep.append(d)
    print(json.dumps(d, ensure_ascii=False)[:900])
json.dump(rep, open(f"{out}/{tag}.json", "w"), indent=1, ensure_ascii=False)
