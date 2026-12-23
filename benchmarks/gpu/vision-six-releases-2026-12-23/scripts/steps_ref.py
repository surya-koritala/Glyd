#!/usr/bin/env python3
"""The class's scores of each token of its own f32 reply (gen_ref.py), read back in one pass on the CPU in f32 and in bf16: OUT.json, a step's 20 best tokens as
the text each adds with its log-probability.   usage: steps_ref.py MODEL_DIR REF.json OUT.json [IMAGE:fine]..."""
import json, os, sys
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
model, ref, out, fines = sys.argv[1], json.load(open(sys.argv[2]))["replies"], sys.argv[3], {a.removesuffix(":fine") for a in sys.argv[4:]}
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
proc = AutoProcessor.from_pretrained(model)
if hasattr(proc.image_processor, "size") and "longest_edge" in (proc.image_processor.size or {}):
    proc.image_processor.size = {"shortest_edge": proc.image_processor.size["shortest_edge"], "longest_edge": min(proc.image_processor.size["longest_edge"], 1 << 20)}
res = {}
for dtype, tag in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
    m = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).eval()
    for p, r0 in ref.items():
        ids = r0["f32"]["ids"]
        messages = [{"role": "user", "content": [{"type": "image", "image": Image.open(p).convert("RGB")}, {"type": "text", "text": r0["ask"]}]}]
        kw = {"processor_kwargs": {"fine_route": True}} if p in fines else {}
        r = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", **kw)
        r = {a: (v.to(dtype) if v.is_floating_point() else v) for a, v in r.items()}
        with torch.no_grad():
            # (greedy steps held to the f32 reply's tokens, each step's scores kept: the cached decode the reply itself was made by)
            g = m.generate(**r, max_new_tokens=len(ids), min_new_tokens=len(ids), do_sample=False, output_logits=True, return_dict_in_generate=True,
                           prefix_allowed_tokens_fn=lambda b, s, n=r["input_ids"].shape[1]: [ids[min(len(s) - n, len(ids) - 1)]])
        steps = []
        for i, x in enumerate(g.logits):
            t = x[0].float().log_softmax(-1).topk(20)
            steps.append([[proc.tokenizer.decode([j]), round(v, 5)] for v, j in zip(t.values.tolist(), t.indices.tolist())])
        res.setdefault(p, {"ask": r0["ask"], "tokens": [proc.tokenizer.decode([i]) for i in ids]})[tag] = steps
        json.dump(res, open(out, "w"))
        print(tag, p, len(steps), "steps", flush=True)
    del m
