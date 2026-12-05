#!/usr/bin/env python3
"""An image's pixel tensor as the release's own processor makes it (transformers' Granite4VisionProcessor with the release's
processor_config.json: the LLaVA-NeXT image processor's tiles), set beside the engine's (NAME.patches.bf16, NAME.json from
`towercheck --patches=1`), and the image's count of tokens in the text beside the engine's. No code of the repository is run.
usage: pixels_ref.py MODEL_DIR IMAGE ENGINE_PATCHES ENGINE_JSON"""
import json, sys
import numpy as np, torch, transformers
from PIL import Image
from transformers import AutoProcessor

model, image, patches, grid = sys.argv[1:5]
proc = AutoProcessor.from_pretrained(model)
img = Image.open(image)
out = proc(images=[img], text="<image>\n", return_tensors="pt")
ref = out["pixel_values"].float()[0]  # [tiles, 3, side, side]
tokens = int((out["input_ids"][0] == proc.image_token_id).sum())
g = json.load(open(grid))
tiles, _, side, _ = ref.shape
p = 16
raw = np.fromfile(patches, dtype=np.uint16)
print(f"transformers {transformers.__version__} {type(proc).__name__} / {type(proc.image_processor).__name__}: image {img.size[0]} x {img.size[1]} ({img.format}), "
      f"pixel_values {list(ref.shape)}, image_sizes {out['image_sizes'].tolist()}, {tokens} image tokens; the engine: {g['tiles'][0]} x {g['tiles'][1]} tiles beside the base, {g['tokens']} tokens, {raw.size} values")
if raw.size != ref.numel() or tokens != g["tokens"]:
    print("FAIL: the sizes or the token counts differ"); sys.exit(1)
# the engine's patches: [tiles, rows of patches, columns of patches, channel, y, x] -> [tiles, channel, side, side]
ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float().reshape(tiles, side // p, side // p, 3, p, p).permute(0, 3, 1, 4, 2, 5).reshape(tiles, 3, side, side)
d = (ours - ref).abs()
as_bf16 = ref.to(torch.bfloat16).float()
same = int((ours == as_bf16).sum())
levels = torch.round(d / (2 / 255))
# (the reference's f32 values against the same 8-bit levels normalized as the engine does, (x - 127.5) / 127.5, in f32)
lv = torch.round(ref * 127.5 + 127.5)
f32 = float(((lv - 127.5) / 127.5 - ref).abs().max())
print(f"values the same as the processor's rounded to bf16: {same} of {ref.numel()} ({100*same/ref.numel():.4f}%); largest difference from its f32 values {float(d.max()):.6f} "
      f"(a pixel level is {2/255:.6f}); values a level or more apart: {int((levels >= 1).sum())}; the processor's f32 values against (level - 127.5) / 127.5 in f32: {f32:.3e} at most")
sys.exit(0 if same == ref.numel() else 1)
