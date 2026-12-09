#!/usr/bin/env python3
"""The image's patches as the release's own image processor makes them (CohereCompassImageProcessor from the release's preprocessor_config.json,
its top lowered to the engine's 1,048,576 pixels), set beside the engine's (`towercheck MODEL IMAGE --patches=1 --out D`: NAME.patches.bf16,
NAME.json). No code of the repository is run.
usage: pixels_ref.py MODEL_DIR IMAGE ENGINE_PATCHES ENGINE_JSON"""
import json, sys
import numpy as np, torch, transformers
from PIL import Image
from transformers import AutoImageProcessor

model, image, patches, grid = sys.argv[1:5]
proc = AutoImageProcessor.from_pretrained(model)
proc.size = {"shortest_edge": proc.size["shortest_edge"], "longest_edge": 1 << 20}
out = proc(images=[Image.open(image).convert("RGB")], return_tensors="pt")
ref = out["pixel_values"].float().reshape(-1, out["pixel_values"].shape[-1])
thw = out["image_grid_thw"].tolist()[0]
g = json.load(open(grid))
raw = np.fromfile(patches, dtype=np.uint16)
ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float().reshape(ref.shape[0], -1) if raw.size == ref.numel() else None
print(f"{image}: transformers {transformers.__version__} {type(proc).__name__}: grid {thw}, pixel_values {list(ref.shape)}; the engine's grid {g['grid_thw']}, {raw.size} values")
if ours is None or thw != g["grid_thw"]:
    print("FAIL: the grids or the sizes differ"); sys.exit(1)
same = int((ours == ref.to(torch.bfloat16).float()).sum())
print(f"largest difference {float((ours - ref).abs().max()):.6f}; values the same as the processor's rounded to bf16: {same} of {ref.numel()}")
