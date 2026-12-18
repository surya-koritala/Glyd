#!/usr/bin/env python3
"""Each prompt of the record through the release's own class (transformers' MiniCPMOcrForConditionalGeneration with MiniCPMOcrProcessor and the
release's chat template, the release's weights in bf16 on the CPU), greedy, NEW tokens at most, beside the tokens an engine made (ENGINE.gen.jsonl of
ask.sh): the tokens made the same up to where they part, and at the first token they part the two likeliest tokens of the class's step (a near tie
or not). No code of the repository is run.
usage: gen_ref.py MODEL_DIR PROMPTS ENGINE_GEN NEW OUT_JSONL"""
import base64, io, json, sys, torch
from PIL import Image
from transformers import AutoProcessor, MiniCPMOcrForConditionalGeneration

model, prompts, engine, new, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
torch.set_num_threads(8)
proc = AutoProcessor.from_pretrained(model)
m = MiniCPMOcrForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16, attn_implementation="sdpa").eval()
made = {r["id"]: r["ids"] for r in map(json.loads, open(engine))}
eos = set(m.generation_config.eos_token_id if isinstance(m.generation_config.eos_token_id, list) else [m.generation_config.eos_token_id])
w = open(out, "w")
for line in open(prompts):
    p = json.loads(line)
    images, messages = [], []
    for msg in p["messages"]:
        c = msg["content"]
        if isinstance(c, list):
            parts = []
            for part in c:
                if part["type"] == "image_url":
                    images.append(Image.open(io.BytesIO(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))))
                    parts.append({"type": "image"})
                else:
                    parts.append(part)
            c = parts
        messages.append({"role": msg["role"], "content": c})
    text = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    r = proc(images=images or None, text=[text], return_tensors="pt")
    r = {k: (v.to(torch.bfloat16) if k == "pixel_values" else v) for k, v in r.items()}
    with torch.no_grad():
        g = m.generate(**r, max_new_tokens=new, do_sample=False, output_scores=True, return_dict_in_generate=True)
    n0 = r["input_ids"].shape[1]
    ids = g.sequences[0, n0:].tolist()
    ours = made.get(p["id"], [])
    same = next((i for i, (a, b) in enumerate(zip(ids, ours)) if a != b), min(len(ids), len(ours)))
    gap = None
    if same < len(g.scores) and same < len(ours):
        lp = torch.log_softmax(g.scores[same][0].float(), -1)
        top = torch.topk(lp, 2)
        gap = {"at": same, "class": [[int(i), float(v)] for v, i in zip(top.values, top.indices)], "engine_token_logprob": float(lp[ours[same]])}
    rec = {"id": p["id"], "prompt_tokens": n0, "ids": ids, "text": proc.decode(ids, skip_special_tokens=True), "same_until": same,
           "class_tokens": len(ids), "engine_tokens": len(ours), "parting": gap}
    w.write(json.dumps(rec) + "\n"); w.flush()
    print(f"{p['id']}: {n0} prompt tokens; the class made {len(ids)}, the engine {len(ours)}; the same for the first {same}" +
          ("" if gap is None else f"; at {same} the class's two likeliest {gap['class']}, the engine's token at {gap['engine_token_logprob']:.3f}"))
