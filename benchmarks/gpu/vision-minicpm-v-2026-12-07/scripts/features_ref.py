#!/usr/bin/env python3
"""An image's rows for the text as the release's own model class makes them (transformers' MiniCPMV4_7ForConditionalGeneration.get_image_features
on the CPU, the release's weights in bf16 and in f32), written beside the image for a comparison with the engine's (NAME.rows.bf16 of
`towercheck --out`). No code of the repository is run.
usage: features_ref.py MODEL_DIR OUT_DIR IMAGE..."""
import os, sys, torch, numpy as np
from PIL import Image
from transformers import AutoProcessor, MiniCPMV4_7ForConditionalGeneration

model_dir, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(16)
proc = AutoProcessor.from_pretrained(model_dir)
for dtype in (torch.bfloat16, torch.float32):
    m = MiniCPMV4_7ForConditionalGeneration.from_pretrained(model_dir, dtype=dtype, attn_implementation="sdpa").eval()
    for path in sys.argv[3:]:
        name = os.path.splitext(os.path.basename(path))[0]
        r = proc(images=[Image.open(path)], text=["<|image_pad|>"], return_tensors="pt")
        with torch.no_grad():
            f = m.model.get_image_features(r["pixel_values"].to(dtype), r["target_sizes"]).pooler_output
        rows = torch.cat(f, dim=0).float().numpy()
        tag = "bf16" if dtype == torch.bfloat16 else "f32"
        np.save(f"{out}/{name}.features.{tag}.npy", rows)
        print(name, tag, rows.shape, float(np.abs(rows).max()))
    del m
