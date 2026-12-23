#!/usr/bin/env python3
"""Granite Docling's page as transformers' own processor and class read it, set beside the engine's (NAME.patches.bf16 and NAME.json from `towercheck
--patches=1 --out`): the grid of tiles, every pixel rounded to bf16, the page's tokens in the text by each route; then, with --rows, the class on the CPU in
bf16 and in f32: the router's score, and each route's rows (the main set and each tap's), written as NAME.{coarse,fine}.{bf16,f32}.npy [set, tokens, width].
usage: docling_ref.py MODEL_DIR OUT_DIR [--rows] IMAGE..."""
import json, os, sys
import numpy as np, torch, transformers
from PIL import Image
from transformers import AutoProcessor

rows = "--rows" in sys.argv
model, out, *paths = [a for a in sys.argv[1:] if a != "--rows"]
torch.set_num_threads(12)
proc = AutoProcessor.from_pretrained(model)
print(f"transformers {transformers.__version__}, {type(proc).__name__}, {type(proc.image_processor).__name__}")
image_token, bad, kept = proc.tokenizer.convert_tokens_to_ids("<image>"), 0, []
def prepare(img, fine):
    messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "<doclang>"}]}]
    return proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs={"fine_route": fine})
for path in paths:
    name = os.path.splitext(os.path.basename(path))[0]
    img = Image.open(path).convert("RGB")
    two = [prepare(img, fine) for fine in (False, True)]
    px = two[0]["pixel_values"][0].float()
    n, c, h, w = px.shape
    g, p = h // 16, 16
    ref = px.reshape(n, c, g, p, g, p).permute(0, 2, 4, 1, 3, 5).reshape(-1)
    e = json.load(open(f"{out}/{name}.json"))
    raw = np.fromfile(f"{out}/{name}.patches.bf16", dtype=np.uint16)
    if raw.size != ref.numel():
        print(f"{name}: FAIL: the processor's {n} tiles ({ref.numel()} values); the engine's {e['page']} ({raw.size})"); bad += 1; continue
    ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
    same = int((ours == ref.to(torch.bfloat16).float()).sum())
    bad += same != ref.numel()
    says = []
    for r, key in zip(two, ("ids", "fine_ids")):
        ids, mine = r["input_ids"][0].tolist(), [image_token if x == 0 else x for x in e[key]]
        at = ids.index(mine[0]) if mine[0] in ids else 0
        ok = ids[at:at + len(mine)] == mine and image_token not in ids[:at] + ids[at + len(mine):]
        says.append(f"{key} {len(mine)} {'the same' if ok else 'DIFFERENT'}"); bad += not ok
    print(f"{name}: {img.size[0]} x {img.size[1]}, tiles {e['page']} ({n} with the page's own): {same} of {ref.numel()} pixels the processor's rounded to bf16; "
          f"largest difference {float((ours - ref).abs().max()):.6f}; the page's tokens: {', '.join(says)}")
    kept.append((name, two))
if rows:
    from transformers import AutoModelForImageTextToText
    for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        m = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype).eval()
        for name, two in kept:
            with torch.no_grad():
                for r, route in zip(two, ("coarse", "fine")):
                    o = m.model.get_image_features(r["pixel_values"].to(dtype), r["pixel_attention_mask"], tile_fine_mask=r.get("tile_fine_mask"), return_dict=True)
                    sets = [torch.cat(list(o.pooler_output))] + [torch.cat(list(f)) for f in o.deepstack_features]
                    np.save(f"{out}/{name}.{route}.{tag}.npy", torch.stack(sets).float().numpy())
                score = torch.sigmoid(o.router_logits).float().tolist() if o.router_logits is not None else None
            print(f"{name} {tag}: router {score}, threshold {m.config.density_router_threshold}; fine {tuple(torch.stack(sets).shape)}", flush=True)
        del m
sys.exit(bad)
