#!/usr/bin/env python3
"""Each prompt of the record as the release's own processor makes it (its chat template, then MiniCPMV4_7Processor with the images: their numbers,
marks and tokens) beside the ids an engine fed (ENGINE.ids.jsonl of ask.sh). No code of the repository is run.
usage: prompt_ids_ref.py MODEL_DIR PROMPTS ENGINE_IDS"""
import base64, io, json, sys
from PIL import Image
from transformers import AutoProcessor

model, prompts, engine = sys.argv[1:4]
proc = AutoProcessor.from_pretrained(model)
fed = {r["id"]: r["prompt_ids"] for r in map(json.loads, open(engine))}
same = 0
for line in open(prompts):
    p = json.loads(line)
    images, messages = [], []
    for m in p["messages"]:
        c = m["content"]
        if isinstance(c, list):
            parts = []
            for part in c:
                if part["type"] == "image_url":
                    images.append(Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))))
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            c = parts
        messages.append({"role": m["role"], "content": c})
    text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = proc(images=images or None, text=[text], return_tensors="pt")["input_ids"][0].tolist()
    ok = ids == fed.get(p["id"])
    same += ok
    at = next((i for i, (a, b) in enumerate(zip(ids, fed.get(p["id"]) or [])) if a != b), None)
    print(f"{p['id']}: {len(ids)} tokens from the processor, {len(fed.get(p['id']) or [])} fed; the same: {ok}" + ("" if ok else f" (first difference at {at})"))
print(f"{same} of {len(fed)} prompts the same ids")
