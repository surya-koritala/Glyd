#!/usr/bin/env python3
"""An image's pixel tensor as the release's processor makes it, set beside the engine's (NAME.patches.bf16, NAME.json from `towercheck --patches=1 --out`):
the grid and every value rounded to bf16. Intern-S2-Mobius names transformers' own Qwen2VLImageProcessorFast. Ling 3 names a class of its repository
(BailingMM2ImageProcessor) whose arithmetic is transformers' Qwen2VLImageProcessor's (resize by Pillow, rescale, normalize) with bounds, a mean and a
deviation of its own: transformers' class runs with the release's settings, no code of the repository.
usage: pixels_ref.py MODEL_DIR OUT_DIR IMAGE...   (the most pixels lowered to the engine's 1,048,576)"""
import json, os, sys
import numpy as np, torch, transformers
from PIL import Image

model, out = sys.argv[1], sys.argv[2]
s = json.load(open(f"{model}/preprocessor_config.json"))
kind = s["image_processor_type"]
from transformers.models.qwen2_vl import image_processing_qwen2_vl as fast
if kind == "BailingMM2ImageProcessor":
    from transformers.models.qwen2_vl import image_processing_pil_qwen2_vl as pil
    low, high, cls = s["min_pixels"], s["max_pixels"], pil.Qwen2VLImageProcessorPil
else:
    low, high, cls = s["size"]["shortest_edge"], s["size"]["longest_edge"], fast.Qwen2VLImageProcessor
proc = cls(image_mean=s["image_mean"], image_std=s["image_std"], patch_size=s["patch_size"], temporal_patch_size=s["temporal_patch_size"],
           merge_size=s["merge_size"], size={"shortest_edge": low, "longest_edge": min(high, 1 << 20)})
print(f"transformers {transformers.__version__} {type(proc).__name__} at {kind}'s settings: {low} to {min(high, 1 << 20)} pixels, mean {s['image_mean']}, deviation {s['image_std']}")
bad = 0
for path in sys.argv[3:]:
    name = os.path.splitext(os.path.basename(path))[0]
    img = Image.open(path)
    r = proc(images=[img.convert("RGB")], return_tensors="pt")
    ref, thw = r["pixel_values"].float(), r["image_grid_thw"][0].tolist()
    np.save(f"{out}/{name}.pixels.npy", ref.numpy())
    g = json.load(open(f"{out}/{name}.json"))
    raw = np.fromfile(f"{out}/{name}.patches.bf16", dtype=np.uint16)
    if thw != g["grid_thw"] or raw.size != ref.numel():
        print(f"{name}: FAIL: the processor's grid {thw}, {ref.numel()} values; the engine's {g['grid_thw']}, {raw.size}")
        bad += 1
        continue
    ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
    want = ref.reshape(-1)
    same = int((ours == want.to(torch.bfloat16).float()).sum())
    bad += same != want.numel()
    print(f"{name}: {img.size[0]} x {img.size[1]} ({img.format}), grid {thw}, {g['tokens']} tokens: {same} of {want.numel()} values the processor's rounded to bf16; "
          f"largest difference from its f32 values {float((ours - want).abs().max()):.6f}")
sys.exit(bad)
