#!/usr/bin/env python3
"""The image's patches as transformers' own Qwen2-VL image processor makes them with the release's settings (processor_config.json's image_processor:
patches of 16 in blocks of 2, two frames, mean and deviation 0.5, bicubic, the same bounds), set beside the engine's (NAME.patches.bf16, NAME.json).
The release's own processor class is code in its repository, which is not run here: its file says the same steps as this class.
usage: pixels_ref.py IMAGE PROCESSOR_CONFIG ENGINE_PATCHES ENGINE_JSON"""
import json, sys
import numpy as np, torch, transformers
from PIL import Image
from transformers import Qwen2VLImageProcessor

image, cfg, patches, grid = sys.argv[1:5]
ip = json.load(open(cfg))["image_processor"]
size = dict(ip["size"]); size["longest_edge"] = min(size["longest_edge"], 1 << 20)
proc = Qwen2VLImageProcessor(patch_size=ip["patch_size"], merge_size=ip["merge_size"], temporal_patch_size=ip["temporal_patch_size"], size=size,
                             image_mean=ip["image_mean"], image_std=ip["image_std"], resample=ip["resample"], rescale_factor=ip["rescale_factor"])
out = proc(images=[Image.open(image).convert("RGB")], return_tensors="pt")
ref = out["pixel_values"].float().reshape(-1, out["pixel_values"].shape[-1])
thw = out["image_grid_thw"].tolist()[0]
g = json.load(open(grid))
raw = np.fromfile(patches, dtype=np.uint16)
ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float().reshape(ref.shape[0], -1) if raw.size == ref.numel() else None
print(f"transformers {transformers.__version__} {type(proc).__name__}: grid {thw}, pixel_values {list(ref.shape)}; the engine's grid {g['grid_thw']}, {raw.size} values")
if ours is None or thw != g["grid_thw"]:
    print("FAIL: the grids or the sizes differ"); sys.exit(1)
d = (ours - ref).abs()
as_bf16 = ref.to(torch.bfloat16).float()
same = int((ours == as_bf16).sum())
# (a pixel's step is 2 / 255 after the normalization: a difference of a step is one 8-bit level of the resized image)
levels = torch.round(d / (2 / 255))
print(f"largest difference {float(d.max()):.6f} (a pixel level is {2/255:.6f}); values the same as the reference rounded to bf16: {same} of {ref.numel()} ({100*same/ref.numel():.3f}%); "
      f"values a level or more apart: {int((levels >= 1).sum())}, two or more: {int((levels >= 2).sum())}")
