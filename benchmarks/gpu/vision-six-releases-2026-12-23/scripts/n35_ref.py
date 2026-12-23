#!/usr/bin/env python3
"""The release's own recipe (its README's transformers example) on the CPU, in f32 and in bf16: each input's vector and its count of tokens.
usage: n35_ref.py MODEL_DIR OUT.json IMAGE..."""
import json, sys
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

d, out, pictures = sys.argv[1], sys.argv[2], sys.argv[3:]
torch.set_num_threads(12)
NEMO = "NeMo Framework offers comprehensive functionalities for developing both LLMs and Multimodal Models."
BIO = "A biological foundation model designed to analyze and generate DNA, RNA, and protein sequences."
INPUTS = [("query", "query:", "What is NVIDIA NeMo Framework?", []), ("text", "passage:", NEMO, []), ("biology", "passage:", BIO, [])]
for p in pictures:
    n = p.rsplit("/", 1)[-1]
    INPUTS += [("image:" + n, "passage:", None, [p]), ("both:" + n, "passage:", NEMO, [p])]
INPUTS.append(("two", "passage:", NEMO, pictures[:2]))
proc = AutoProcessor.from_pretrained(d)
got = {n: {"prefix": p, "text": t, "images": i} for n, p, t, i in INPUTS}
for name, dtype in (("f32", torch.float32), ("bf16", torch.bfloat16)):
    m = AutoModel.from_pretrained(d, dtype=dtype).eval()
    for n, prefix, text, images in INPUTS:
        content = [{"type": "image", "image": Image.open(p).convert("RGB")} for p in images]
        if text is not None:
            content.append({"type": "text", "text": text})
        x = proc.apply_chat_template([{"role": "system", "content": prefix}, {"role": "user", "content": content}], tokenize=True, return_dict=True, return_tensors="pt")
        if images:
            x["pixel_values"] = x["pixel_values"].to(dtype)
        with torch.inference_mode():
            h = m(**x).last_hidden_state
            mask = x["attention_mask"].unsqueeze(-1)
            v = torch.nn.functional.normalize(((h * mask).sum(1) / mask.sum(1)).float(), dim=-1)[0]
        got[n][name] = v.tolist()
        got[n]["ids"] = x["input_ids"][0].tolist()
        print(name, n, len(got[n]["ids"]), "tokens", flush=True)
    del m
q = torch.tensor(got["query"]["f32"])
for n in got:
    print(n, "to the query:", " ".join(f"{k} {float(torch.tensor(got['query'][k]) @ torch.tensor(got[n][k])):.6f}" for k in ("f32", "bf16")))
json.dump(got, open(out, "w"))
print("REF-DONE")
