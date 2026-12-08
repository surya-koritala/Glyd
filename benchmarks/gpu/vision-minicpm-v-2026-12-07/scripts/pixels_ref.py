#!/usr/bin/env python3
"""An image's pixel tensor as the release's own processor makes it (transformers' MiniCPMV4_7Processor with the release's preprocessor_config.json:
its MiniCPMV4_6ImageProcessor's thumbnail and slices), set beside the engine's (NAME.patches.bf16, NAME.json from `towercheck --patches=1`): each
crop's patches put in the engine's cut (blocks of 4 x 4 patches, a block's quarters of 2 x 2, a quarter's patches, each in row order), the crops'
sizes, and the image's place in the text (its number, its marks and its tokens) beside the engine's. No code of the repository is run.
usage: pixels_ref.py MODEL_DIR IMAGE ENGINE_PATCHES ENGINE_JSON"""
import json, sys
import numpy as np, torch, transformers
from PIL import Image
from transformers import AutoProcessor

model, image, patches, grid = sys.argv[1:5]
proc = AutoProcessor.from_pretrained(model)
img = Image.open(image)
out = proc(images=[img], text=["<|image_pad|>"], return_tensors="pt")
ref = out["pixel_values"].float()[0]  # [3, 14, patches x 14]
crops = out["target_sizes"].tolist()
ids = out["input_ids"][0].tolist()
g = json.load(open(grid))
raw = np.fromfile(patches, dtype=np.uint16)
p = 14
print(f"transformers {transformers.__version__} {type(proc).__name__} / {type(proc.image_processor).__name__}: image {img.size[0]} x {img.size[1]} ({img.format}), "
      f"pixel_values {list(out['pixel_values'].shape)}, crops {crops}; the engine: crops {g['crops']}, slices {g['slices']}, {g['tokens']} tokens, {raw.size} values")
ok = True
if crops != g["crops"] or raw.size != ref.numel():
    print("FAIL: the crops or the sizes differ"); sys.exit(1)
# the processor's patches in the engine's cut
vals, at = [], 0
for gh, gw in crops:
    n = gh * gw
    c = ref[:, :, at * p:(at + n) * p].reshape(3, p, n, p).permute(2, 0, 1, 3)  # [n, 3, 14, 14], a crop's patches in row order
    at += n
    order = [(br * 4 + q // 2 * 2 + i // 2) * gw + bc * 4 + q % 2 * 2 + i % 2 for br in range(gh // 4) for bc in range(gw // 4) for q in range(4) for i in range(4)]
    vals.append(c[order])
want = torch.cat(vals).reshape(-1)
ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
same = int((ours == want.to(torch.bfloat16).float()).sum())
d = (ours - want).abs()
lv = torch.round(want * 127.5 + 127.5)
f32 = float(((lv - 127.5) / 127.5 - want).abs().max())
print(f"values the same as the processor's rounded to bf16: {same} of {want.numel()} ({100*same/want.numel():.4f}%); largest difference from its f32 values {float(d.max()):.6f} "
      f"(a pixel level is {2/255:.6f}); the processor's f32 values against (level - 127.5) / 127.5 in f32: {f32:.3e} at most")
image_tokens = sum(1 for t in ids if t == proc.image_token_id)
print(f"the image's place in the text: {len(ids)} tokens ({image_tokens} image tokens) from the processor, {len(g['ids'])} from the engine; the same ids: {ids == g['ids']}")
sys.exit(0 if same == want.numel() and ids == g["ids"] and image_tokens == g["tokens"] else 1)
