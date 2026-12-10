"""banana_trace.py URL OUT: test_parallel.py's fourth prompt ("Write the word banana 40 times, separated by spaces.", temperature 0, 300 tokens at most),
asked again and again: three times whole with log-probabilities (the five likeliest at the reply's last tokens), three times streamed alone as the test
asks it, and twice streamed with the test's other three prompts at once; the words of each reply counted. OUT/banana.json. Standard library only."""
import http.client, json, sys, threading, time, urllib.parse, urllib.request

url, out = sys.argv[1], sys.argv[2]
PROMPTS = ["Count from 1 to 60, separated by spaces.", "List the letters of the English alphabet from A to Z, separated by spaces.",
           "Count down from 50 to 1, separated by spaces.", "Write the word banana 40 times, separated by spaces."]
B = PROMPTS[3]


def whole(p):
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0, "logprobs": True, "top_logprobs": 5}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        v = json.load(r)
    c = v["choices"][0]
    lp = (c.get("logprobs") or {}).get("content") or []
    return {"words": len(c["message"]["content"].split()), "tokens": len(lp), "finish": c.get("finish_reason"),
            "last_tokens": [(x["token"], round(x["logprob"], 4), [(t["token"], round(t["logprob"], 4)) for t in x["top_logprobs"]]) for x in lp[-3:]]}


def streamed(p, res, i):
    u = urllib.parse.urlparse(url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": p}], "max_tokens": 300, "temperature": 0, "stream": True}),
              {"Content-Type": "application/json"})
    text, finish = "", None
    for line in c.getresponse():
        line = line.decode().strip()
        if line.startswith("data:") and line != "data: [DONE]":
            for ch in json.loads(line[5:]).get("choices", []):
                text += ch.get("delta", {}).get("content") or ""
                finish = ch.get("finish_reason") or finish
    res[i] = {"words": len(text.split()), "finish": finish, "end": text[-20:]}


rec = {"whole_alone": [whole(B) for _ in range(3)]}
alone = []
for _ in range(3):
    r = [None]
    streamed(B, r, 0)
    alone.append(r[0])
rec["streamed_alone"] = alone
rec["streamed_with_three_others"] = []
for _ in range(2):
    r = [None] * 4
    th = [threading.Thread(target=streamed, args=(PROMPTS[i], r, i)) for i in range(4)]
    [t.start() for t in th]
    [t.join() for t in th]
    rec["streamed_with_three_others"].append(r[3])
for k, v in rec.items():
    for x in v:
        print(k, json.dumps(x, ensure_ascii=False))
json.dump(rec, open(f"{out}/banana.json", "w"), indent=1, ensure_ascii=False)
