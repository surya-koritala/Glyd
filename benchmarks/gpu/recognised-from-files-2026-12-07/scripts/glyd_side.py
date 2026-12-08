# The engine side of the comparison: each prompt tokenized by the served model, then its greedy reply (temperature 0) of N tokens as token ids, with each
# place top logprobs, from /v1/completions given the prompt as token ids. Writes JSON to argv[2].
import json, sys, urllib.request
base, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
prompts = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "In 1905, Albert Einstein published four papers that",
    "The three primary colors of light are",
    "Water boils at a temperature of",
    "Once upon a time, in a small village by the sea,",
]
def post(path, body):
    r = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))
rows = []
for p in prompts:
    ids = post("/tokenize", {"prompt": p, "add_special_tokens": False})["tokens"]
    r = post("/v1/completions", {"prompt": ids, "max_tokens": n, "temperature": 0, "logprobs": 5, "return_token_ids": True, "ignore_eos": True})
    c = r["choices"][0]
    rows.append({"prompt": p, "prompt_ids": ids, "ids": c.get("token_ids"), "text": c["text"], "top": c.get("logprobs", {}).get("top_logprobs")})
json.dump({"engine": "glyd", "rows": rows}, open(out, "w"), indent=1)
for r in rows:
    print(len(r["prompt_ids"]), "->", (r["ids"] or [])[:12])
