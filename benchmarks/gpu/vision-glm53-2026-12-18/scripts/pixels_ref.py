#!/usr/bin/env python3
"""An image's pixel tensor as the release's own processor makes it (transformers' Glm5NextProcessor with the release's processor_config.json: its
Glm5NextImageProcessor's canvas, padding and patches), set beside the engine's (NAME.patches.bf16, NAME.json from `towercheck --patches=1`): the
grid, every value rounded to bf16, and the image's place in the text (the chat template's marks and the image's tokens). No code of the repository is run.
usage: pixels_ref.py MODEL_DIR IMAGE ENGINE_PATCHES ENGINE_JSON [MOST]   (MOST: the processor's max_image_tokens, the engine's bound of 1,048,576
pixels being 1,337 tokens; unsaid, the release's)"""
import json, sys
import numpy as np, torch, transformers
from PIL import Image
from transformers import AutoProcessor

model, image, patches, grid = sys.argv[1:5]
proc = AutoProcessor.from_pretrained(model)
img = Image.open(image)
most = {"max_image_tokens": int(sys.argv[5])} if len(sys.argv) > 5 else {}
out = proc(images=[img], text=["<|begin_of_image|><|image|><|end_of_image|>"], return_tensors="pt", **most)
ref = out["pixel_values"].float()
thw = out["image_grid_thw"][0].tolist()
ids = out["input_ids"][0].tolist()
g = json.load(open(grid))
raw = np.fromfile(patches, dtype=np.uint16)
print(f"transformers {transformers.__version__} {type(proc).__name__} / {type(proc.image_processor).__name__}: image {img.size[0]} x {img.size[1]} ({img.format}), "
      f"pixel_values {list(ref.shape)}, grid_thw {thw}; the engine: grid {g['grid_thw']}, {g['tokens']} tokens, {raw.size} values")
if thw != g["grid_thw"] or raw.size != ref.numel():
    print("FAIL: the grids or the sizes differ"); sys.exit(1)
want = ref.reshape(-1)
ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
same = int((ours == want.to(torch.bfloat16).float()).sum())
print(f"values the same as the processor's rounded to bf16: {same} of {want.numel()} ({100*same/want.numel():.4f}%); largest difference from its f32 values {float((ours - want).abs().max()):.6f}")
image_tokens = sum(1 for t in ids if t == proc.image_token_id)
print(f"the image's tokens in the text: {image_tokens} from the processor, {g['tokens']} from the engine ({len(ids)} tokens with the marks)")
sys.exit(0 if same == want.numel() and image_tokens == g["tokens"] else 1)
