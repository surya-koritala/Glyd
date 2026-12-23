#!/usr/bin/env python3
"""An image's rows for the text as transformers' own class of the tower makes them (Qwen3VLVisionModel on the CPU, built from the release's vision_config,
its weights the release's), in bf16 and in f32, on the processor's pixels (pixels_ref.py's NAME.pixels.npy), written beside the image. Ling 3's tower is the
class's with its merger's two products the release's `linear_proj` (4,608 to the text's 2,560, GELU, 2,560 to 2,560). No code of the repository is run.
usage: features_ref.py MODEL_DIR OUT_DIR IMAGE_NAME..."""
import json, sys
import numpy as np, torch
from safetensors import safe_open
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

model, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(8)
c = json.load(open(f"{model}/config.json"))
v = {k: x for k, x in c["vision_config"].items() if k not in ("model_type", "disable_merger_proj")}
ling = c["vision_config"].get("disable_merger_proj", False)
if ling:
    v["out_hidden_size"] = c["text_config"]["hidden_size"]
cfg = Qwen3VLVisionConfig(**v)
cfg._attn_implementation = "sdpa"
w = {}
with safe_open(f"{model}/tower.safetensors", "pt") as s:
    for k in s.keys():
        n = k.removeprefix("model.visual.").replace("linear_proj.0.", "merger.linear_fc1.").replace("linear_proj.2.", "merger.linear_fc2.")
        w[n] = s.get_tensor(k)
for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
    m = Qwen3VLVisionModel(cfg)
    if ling:
        d = v["out_hidden_size"]
        m.merger.linear_fc1, m.merger.linear_fc2 = torch.nn.Linear(4 * cfg.hidden_size, d), torch.nn.Linear(d, d)
    m = m.to(dtype).eval()
    missing, unexpected = m.load_state_dict({k: x.to(dtype) for k, x in w.items()}, strict=False)
    assert not unexpected and all("inv_freq" in x for x in missing), (missing, unexpected)
    for name in sys.argv[3:]:
        px = torch.from_numpy(np.load(f"{out}/{name}.pixels.npy")).to(dtype)
        g = json.load(open(f"{out}/{name}.json"))["grid_thw"]
        with torch.no_grad():
            r = m(px, grid_thw=torch.tensor([g]))
        rows = (r.pooler_output if hasattr(r, "pooler_output") else r[0])
        rows = (rows[0] if isinstance(rows, (tuple, list)) else rows).float().numpy()
        np.save(f"{out}/{name}.features.{tag}.npy", rows)
        print(name, tag, rows.shape, float(np.abs(rows).max()))
    del m
