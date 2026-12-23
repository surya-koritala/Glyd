#!/usr/bin/env python3
"""Cosmos3-Edge's images in transformers' own classes on the CPU, beside the engine's.
  cosmos_ref.py pixels DIR OUT IMAGE...            the processor's pixels against NAME.patches.bf16 (`towercheck --patches=1 --out OUT`), rounded to bf16
  cosmos_ref.py rows DIR OUT IMAGE...              the tower's and projector's rows for the text, in bf16 and in f32 (NAME.features.{bf16,f32}.npy)
  cosmos_ref.py logits DIR OUT IMAGE...            the whole model's logits (bf16) of the engine's own prompt (OUT/NAME.requests.jsonl of `visioncheck logits`),
                                                   its image's place as long as its tokens: OUT/NAME.ref.{image,text}.f32
The most pixels lowered to the engine's 1,048,576. No code of the repository is run."""
import json, os, sys
import numpy as np, torch, transformers
from PIL import Image
from safetensors import safe_open

what, model, out, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
from transformers.models.cosmos3_edge import modeling_cosmos3_edge as M
from transformers.models.cosmos3_edge.configuration_cosmos3_edge import Cosmos3EdgeConfig
from transformers.models.cosmos3_edge.image_processing_cosmos3_edge import Cosmos3EdgeImageProcessor
s = json.load(open(f"{model}/processor_config.json"))["image_processor"]
proc = Cosmos3EdgeImageProcessor(size={"shortest_edge": s["size"]["shortest_edge"], "longest_edge": min(s["size"]["longest_edge"], 1 << 20)},
                                 patch_size=s["patch_size"], merge_size=s["merge_size"], image_mean=s["image_mean"], image_std=s["image_std"])
stem = lambda p: os.path.splitext(os.path.basename(p))[0]
def pixels(p):
    r = proc(images=[Image.open(p).convert("RGB")], return_tensors="pt")
    return r["pixel_values"].float(), r["image_grid_thw"]
bad = 0
if what == "pixels":
    print(f"transformers {transformers.__version__} {type(proc).__name__}")
    for p in paths:
        ref, grid = pixels(p)
        g = json.load(open(f"{out}/{stem(p)}.json"))
        raw = np.fromfile(f"{out}/{stem(p)}.patches.bf16", dtype=np.uint16)
        if raw.size != ref.numel():
            print(f"{stem(p)}: FAIL: the processor's grid {grid.tolist()}, {ref.numel()} values; the engine's {g}, {raw.size}")
            bad += 1
            continue
        ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
        want = ref.reshape(-1)
        same = int((ours == want.to(torch.bfloat16).float()).sum())
        bad += same != want.numel()
        print(f"{stem(p)}: {Image.open(p).size}, grid {grid.tolist()}, {g['tokens']} tokens: {same} of {want.numel()} values the processor's rounded to bf16; "
              f"largest difference from its f32 values {float((ours - want).abs().max()):.6f}")
elif what == "rows":
    c = Cosmos3EdgeConfig(**json.load(open(f"{model}/config.json")))
    c.vision_config._attn_implementation = "sdpa"
    w = {}
    with safe_open(f"{model}/vision_encoder/model.safetensors", "pt") as f:
        for k in f.keys():
            w[k] = f.get_tensor(k)
    for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        v = M.Cosmos3EdgeVisionModel._from_config(c.vision_config).to(dtype).eval()
        m = M.Cosmos3EdgePatchMerger(c).to(dtype).eval()
        v.load_state_dict({k.removeprefix("model.visual."): x.to(dtype) for k, x in w.items() if k.startswith("model.visual.")}, strict=True)
        m.load_state_dict({k.removeprefix("model.projector."): x.to(dtype) for k, x in w.items() if k.startswith("model.projector.")}, strict=True)
        for p in paths:
            px, grid = pixels(p)
            with torch.no_grad():
                rows = m(v(px.to(dtype), grid_thw=grid).last_hidden_state).float().numpy()
            np.save(f"{out}/{stem(p)}.features.{tag}.npy", rows)
            print(stem(p), tag, rows.shape, float(np.abs(rows).max()), flush=True)
else:
    m = M.Cosmos3EdgeForConditionalGeneration.from_pretrained(model, dtype=torch.bfloat16).eval()
    for p in paths:
        reqs = [json.loads(x) for x in open(f"{out}/{stem(p)}.requests.jsonl")]
        for r, tag in zip(reqs, ("image", "text")):
            ids, kw = list(r["ids"]), {}
            if r["images"]:
                px, grid = pixels(p)
                n = int(grid.prod()) // 4
                at = ids.index(m.config.image_token_id)
                ids[at:at + 1] = [m.config.image_token_id] * n
                kw = {"pixel_values": px.to(torch.bfloat16), "image_grid_thw": grid}
            t = torch.tensor([ids])
            kw["mm_token_type_ids"] = (t == m.config.image_token_id).int()
            if not r["images"]:
                kw = {}
            with torch.no_grad():
                lo = m(input_ids=t, **kw).logits[0].float()
            rows = lo[r["score_from"] - 1:len(ids) - 1].numpy()
            rows.astype("<f4").tofile(f"{out}/{stem(p)}.ref.{tag}.f32")
            print(stem(p), tag, len(ids), "ids", rows.shape, "first", [int(x) for x in rows.argmax(1)[:12]], flush=True)
sys.exit(bad)
