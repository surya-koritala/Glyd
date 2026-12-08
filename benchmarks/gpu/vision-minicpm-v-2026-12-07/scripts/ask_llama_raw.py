#!/usr/bin/env python3
"""Each prompt of the record sent to llama.cpp's /completion as the text the release's chat template writes (an image part its media marker, a
message's parts joined by a new line, the thinking off as the template has it), the images beside it: the prompt the release's processor makes, which
llama.cpp's chat endpoint does not (it joins an image and the text after it with no new line). Written as ask.sh writes: OUT.gen.jsonl (the tokens made
and, at each, the likeliest tokens' log-probabilities) and OUT.ids.jsonl (the prompt's count of tokens; its ids are not returned).
usage: ask_llama_raw.py URL PROMPTS OUT [TOPK] [NEW]"""
import json, sys, urllib.error, urllib.request

url, prompts, out = sys.argv[1:4]
k, new = (int(sys.argv[4]) if len(sys.argv) > 4 else 5), (int(sys.argv[5]) if len(sys.argv) > 5 else 96)
# the server draws its media marker at random when it starts; /props says which
MARK = json.loads(urllib.request.urlopen(url + "/props", timeout=60).read())["media_marker"]


def text_of(messages):
    images, s = [], ""
    for m in messages:
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for p in c:
                if p["type"] == "image_url":
                    images.append(p["image_url"]["url"].split(",", 1)[1])
                    parts.append(MARK)
                else:
                    parts.append(p["text"])
            c = "\n".join(parts)
        c = c.strip()
        if m["role"] == "user":
            s += f"<|im_start|>user\n{c}<|im_end|>\n"
        else:
            s += f"<|im_start|>assistant\n<think>\n\n</think>\n\n{c}<|im_end|>\n"
    return s + "<|im_start|>assistant\n<think>\n\n</think>\n\n", images


with open(f"{out}.gen.jsonl", "w") as g, open(f"{out}.ids.jsonl", "w") as ids:
    for line in open(prompts):
        p = json.loads(line)
        text, images = text_of(p["messages"])
        body = {"prompt": {"prompt_string": text, "multimodal_data": images}, "n_predict": new, "temperature": 0, "n_probs": k,
                "repeat_penalty": 1.0, "cache_prompt": False, "return_tokens": True, "seed": 0}
        req = urllib.request.Request(url + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            r = json.loads(urllib.request.urlopen(req, timeout=600).read())
        except urllib.error.HTTPError as e:
            print(p["id"], "refused:", e.read().decode()[:300])
            continue
        top = []
        for c in r.get("completion_probabilities", []):
            lp = lambda e: e.get("logprob", e.get("prob"))
            row = {e["id"]: lp(e) for e in c.get("top_logprobs", c.get("top_probs", []))}
            row.setdefault(c["id"], lp(c))
            top.append(sorted(([i, v] for i, v in row.items()), key=lambda x: -x[1]))
        g.write(json.dumps({"id": p["id"], "finish": r.get("stop_type"), "ids": r.get("tokens", [c["id"] for c in r.get("completion_probabilities", [])]), "top": top}) + "\n")
        ids.write(json.dumps({"id": p["id"], "prompt_ids": None, "prompt_tokens": r.get("tokens_evaluated"), "text": r.get("content")}) + "\n")
        print(p["id"], r.get("tokens_evaluated"), repr(r.get("content", ""))[:80])
