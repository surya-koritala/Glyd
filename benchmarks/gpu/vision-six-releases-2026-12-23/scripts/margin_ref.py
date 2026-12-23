#!/usr/bin/env python3
"""Where the engine's greedy reply left transformers' (serve_vs.py): the class's logits of the tokens at that place, on the CPU, in f32 and bf16.
usage: margin_ref.py MODEL_DIR REF.json IMAGE[:fine]=CHARS...   (CHARS: the characters the two replies share)"""
import json, os, sys
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
model, ref = sys.argv[1], json.load(open(sys.argv[2]))["replies"]
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
proc = AutoProcessor.from_pretrained(model)
if hasattr(proc.image_processor, "size") and "longest_edge" in (proc.image_processor.size or {}):
    proc.image_processor.size = {"shortest_edge": proc.image_processor.size["shortest_edge"], "longest_edge": min(proc.image_processor.size["longest_edge"], 1 << 20)}
for dtype, tag in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
    m = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).eval()
    for arg in sys.argv[3:]:
        path, chars = arg.rsplit("=", 1)
        fine, p = path.endswith(":fine"), path.removesuffix(":fine")
        ids = ref[p]["f32"]["ids"]
        k = 0
        while k < len(ids) and len(proc.tokenizer.decode(ids[: k + 1], skip_special_tokens=False)) <= int(chars):
            k += 1
        messages = [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")}, {"type": "text", "text": ref[p]["ask"]}]}]
        kw = {"processor_kwargs": {"fine_route": True}} if fine else {}
        r = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kw)
        r = {a: (v.to(dtype) if v.is_floating_point() else v) for a, v in r.items()}
        n = r["input_ids"].shape[1]
        with torch.no_grad():
            g = m.generate(**r, max_new_tokens=k + 1, min_new_tokens=k + 1, do_sample=False, output_logits=True, return_dict_in_generate=True)
        same = g.sequences[0, n:n + k].tolist() == ids[:k]
        lp = g.logits[k][0].float().log_softmax(-1)
        t = lp.topk(4)
        gaps = sorted((float(x[0].float().topk(2).values.diff().abs()), i) for i, x in enumerate(g.logits))[:4]
        print(tag, p, f"token {k} (its reply's own tokens before it: {same}):", [(proc.tokenizer.decode([i]), round(v, 3)) for v, i in zip(t.values.tolist(), t.indices.tolist())],
              "the smallest gaps up to it:", [(i, round(v, 3)) for v, i in gaps], flush=True)
    del m
