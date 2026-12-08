#!/usr/bin/env python3
"""Each prompt of the record as the release's own processor makes it (its chat template, then CohereCompassProcessor with the images: each image's
place made as many `<|IMAGE_PAD|>` tokens as its rows) beside the ids an engine fed (ENGINE.ids.jsonl of ask.sh). No code of the repository is run.
usage: prompt_ids_ref.py MODEL_DIR PROMPTS ENGINE_IDS [MAX_PIXELS]"""
import base64, io, json, sys
import transformers
from PIL import Image
from transformers import AutoProcessor

model, prompts, engine = sys.argv[1:4]
most = int(sys.argv[4]) if len(sys.argv) > 4 else 1 << 20
proc = AutoProcessor.from_pretrained(model)
# (the engine's top of an image's pixels, 1,048,576 unless --image-pixels says otherwise: the processor's lowered to it)
proc.image_processor.size = {"shortest_edge": proc.image_processor.size["shortest_edge"], "longest_edge": most}
fed = {r["id"]: r["prompt_ids"] for r in map(json.loads, open(engine))}
print(f"transformers {transformers.__version__} {type(proc).__name__} {type(proc.image_processor).__name__}, images up to {most} pixels")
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
                    images.append(Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))).convert("RGB"))
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            c = parts
        messages.append({"role": m["role"], "content": c})
    text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    out = proc(images=images or None, text=[text], return_tensors="pt")
    ids = out["input_ids"][0].tolist()
    ok = ids == fed.get(p["id"])
    same += ok
    at = next((i for i, (a, b) in enumerate(zip(ids, fed.get(p["id"]) or [])) if a != b), None)
    grids = out["image_grid_thw"].tolist() if "image_grid_thw" in out else []
    print(f"{p['id']}: {len(ids)} tokens from the processor (image grids {grids}), {len(fed.get(p['id']) or [])} fed; the same: {ok}" + ("" if ok else f" (first difference at {at})"))
print(f"{same} of {len(fed)} prompts the same ids")
