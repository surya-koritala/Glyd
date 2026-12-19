#!/usr/bin/env python3
"""An image's rows for the text as the release's own tower class makes them (transformers' Glm5NextVisionModel on the CPU, built from the release's
vision_config, its weights the release's `model.visual.` tensors, in bf16 and in f32), on the processor's pixels, written beside the image for a
comparison with the engine's (NAME.rows.bf16 of `towercheck --out`). No code of the repository is run.
usage: features_ref.py MODEL_DIR OUT_DIR IMAGE..."""
import glob, json, os, sys, torch, numpy as np
from PIL import Image
from safetensors import safe_open
from transformers import AutoProcessor
from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig
from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

model_dir, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(8)
proc = AutoProcessor.from_pretrained(model_dir)
cfg = Glm5NextConfig.from_pretrained(model_dir)
w = {}
for f in glob.glob(f"{model_dir}/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            if k.startswith("model.visual."):
                w[k[len("model.visual."):]] = s.get_tensor(k)
print(f"rope of the tower: {cfg.vision_config.rope_parameters}")
for dtype in (torch.bfloat16, torch.float32):
    cfg.vision_config._attn_implementation = "sdpa"
    m = Glm5NextVisionModel(cfg.vision_config).to(dtype).eval()
    missing, unexpected = m.load_state_dict({k: v.to(dtype) for k, v in w.items()}, strict=False)
    assert not unexpected and all("inv_freq" in x for x in missing), (missing, unexpected)
    for path in sys.argv[3:]:
        name = os.path.splitext(os.path.basename(path))[0]
        r = proc(images=[Image.open(path)], text=["<|image|>"], return_tensors="pt")
        with torch.no_grad():
            f = m(r["pixel_values"].to(dtype), grid_thw=r["image_grid_thw"]).pooler_output
        rows = f.float().numpy()
        tag = "bf16" if dtype == torch.bfloat16 else "f32"
        np.save(f"{out}/{name}.features.{tag}.npy", rows)
        print(name, tag, rows.shape, float(np.abs(rows).max()))
    del m
