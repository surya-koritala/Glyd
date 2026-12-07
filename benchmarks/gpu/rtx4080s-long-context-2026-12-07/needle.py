#!/usr/bin/env python3
"""A needle test against a running `glyd serve`: one fact planted at a depth of a long
prompt of made-up filler, asked for at the end. Standard library only.

    needle.py --url http://127.0.0.1:8000 --tokens 100000 --depth 0.02
    needle.py --write prompt.txt --sentences 3800     # the same prompt as a file, for `glyd run MODEL < prompt.txt`

Prints one JSON line: the prompt's tokens (the server's count), the reply, whether it
holds the planted number, the time to the first token and the whole time."""
import argparse
import json
import random
import time
import urllib.error
import urllib.request

SUBJECTS = "The harbour master|A retired surveyor|The night baker|An apprentice glazier|The village clerk|A travelling tuner|The lock keeper|A young cartographer|The orchard warden|An old ferryman|The station porter|A visiting botanist".split("|")
VERBS = "counted|repaired|catalogued|painted|measured|carried|sorted|polished|recorded|folded|weighed|described".split("|")
THINGS = "copper lanterns|wool blankets|river stones|brass hinges|clay tiles|paper kites|iron nails|glass jars|oak barrels|linen sheets|tin whistles|wicker baskets".split("|")
PLACES = "behind the mill|near the east gate|under the stone bridge|beside the granary|along the canal|at the upper market|in the chapel yard|by the old well|across the meadow|outside the smithy|on the quay|above the tannery".split("|")
TIMES = "before sunrise|after the rain|during the fair|on a quiet afternoon|at the turn of the season|while the bells rang|late in the evening|as the fog lifted".split("|")


def sentence(r, i):
    return (
        f"Entry {i}: {r.choice(SUBJECTS)} {r.choice(VERBS)} {r.randint(2, 97)} {r.choice(THINGS)} "
        f"{r.choice(PLACES)} {r.choice(TIMES)}."
    )


def post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def build(sentences, depth, code, seed):
    r = random.Random(seed)
    lines = [sentence(r, i) for i in range(sentences)]
    needle = f"Note for the record: the access number of the Larkspur archive is {code}."
    lines.insert(int(len(lines) * depth), needle)
    text = "\n".join(lines)
    ask = "What is the access number of the Larkspur archive? Answer with the number alone."
    return [{"role": "user", "content": f"Here is a ledger.\n\n{text}\n\n{ask}"}]


def count(url, messages):
    with post(url + "/v1/glyd/tokenize", {"messages": messages}, 600) as f:
        return json.loads(f.read())["prompt_tokens"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--tokens", type=int, default=100_000, help="the prompt's size to aim for")
    p.add_argument("--depth", type=float, default=0.02, help="where the fact is planted: 0 the start, 1 the end")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--max-tokens", type=int, default=400, help="room for a model that thinks before it answers")
    p.add_argument("--write", help="write the prompt of --sentences entries to this file and stop (for `glyd run MODEL < FILE`)")
    p.add_argument("--sentences", type=int, default=3800)
    a = p.parse_args()
    code = str(random.Random(a.seed * 31 + 5).randint(1_000_000, 9_999_999))
    if a.write:
        with open(a.write, "w") as f:
            f.write(build(a.sentences, a.depth, code, a.seed)[0]["content"])
        print(json.dumps({"planted": code, "sentences": a.sentences, "file": a.write}))
        return
    # (the filler's tokens a sentence from a first count, then the size asked for)
    probe = build(400, a.depth, code, a.seed)
    per = count(a.url, probe) / 401
    messages = build(max(1, int(a.tokens / per) - 1), a.depth, code, a.seed)
    tokens = count(a.url, messages)
    body = {"messages": messages, "max_tokens": a.max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time()
    first, text, usage, refused = None, "", None, None
    try:
        f = post(a.url + "/v1/chat/completions", body, 3600)
    except urllib.error.HTTPError as e:
        # (a prompt longer than the context is refused in words: they are the result)
        f, refused = [], {"status": e.code, "body": e.read().decode(errors="replace")}
    for line in f:
        line = line.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        j = json.loads(line[5:])
        usage = j.get("usage") or usage
        for c in j.get("choices", []):
            d = c.get("delta", {})
            piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
            if piece and first is None:
                first = time.time() - t0
            text += piece
    out = {
        "prompt_tokens": tokens,
        "usage": usage,
        "depth": a.depth,
        "planted": code,
        "reply": text,
        "refused": refused,
        "found": code in text.replace(",", "").replace(" ", ""),
        "first_token_s": first and round(first, 2),
        "total_s": round(time.time() - t0, 2),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
