#!/usr/bin/env python3
"""A release's own reply to a picture and a question, by transformers' class on the CPU, greedy, in bf16 and in f32: OUT.json.
usage: gen_ref.py MODEL_DIR OUT.json N QUESTION IMAGE[:fine]...   (`:fine` a page by Granite Docling's fine route)"""
import json, os, sys
import torch, transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
model, out, n, ask, paths = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5:]
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
proc = AutoProcessor.from_pretrained(model)
if hasattr(proc.image_processor, "size") and "longest_edge" in (proc.image_processor.size or {}):
    proc.image_processor.size = {"shortest_edge": proc.image_processor.size["shortest_edge"], "longest_edge": min(proc.image_processor.size["longest_edge"], 1 << 20)}
res = {}
for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
    m = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).eval()
    for path in paths:
        fine = path.endswith(":fine")
        p = path.removesuffix(":fine")
        messages = [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")}, {"type": "text", "text": ask}]}]
        kw = {"processor_kwargs": {"fine_route": True}} if fine else {}
        r = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kw)
        r = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in r.items()}
        with torch.no_grad():
            g = m.generate(**r, max_new_tokens=n, do_sample=False)
        new = g[0, r["input_ids"].shape[1]:].tolist()
        res.setdefault(p, {"ask": ask, "prompt_tokens": r["input_ids"].shape[1], "n": n})[tag] = {"ids": new, "text": proc.tokenizer.decode(new, skip_special_tokens=False)}
        print(tag, p, r["input_ids"].shape[1], "prompt tokens;", repr(res[p][tag]["text"][:200]), flush=True)
        json.dump({"transformers": transformers.__version__, "replies": res}, open(out, "w"), indent=1)
    del m
