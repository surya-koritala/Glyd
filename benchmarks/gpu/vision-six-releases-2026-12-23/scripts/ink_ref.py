#!/usr/bin/env python3
"""Inkling 2's image tower in transformers' own classes on the CPU, beside the engine's.
  ink_ref.py pixels DIR OUT IMAGE...   the processor's pixels against NAME.patches.bf16 (`towercheck --patches=1 --out OUT`), rounded to bf16, bit for bit
  ink_ref.py rows DIR OUT IMAGE...     the tower's rows for the text, in bf16 and in f32 (NAME.features.{bf16,f32}.npy)
  ink_ref.py taps                      the learned table's places and weights of a few patches (the class's own function)
DIR holds the release's config, its processor's settings and the tensors of its tower (model.visual.*). No code of the repository is run."""
import json, os, sys
import numpy as np, torch, transformers
from PIL import Image
from safetensors import safe_open

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
what = sys.argv[1]
if what == "taps":
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights as f
    for gh, gw in ((10, 26), (32, 32), (4, 80), (50, 2)):
        i, w = f(torch.tensor([[1, gh, gw]]), num_grid_per_side=32, mode="bilinear", align_corners=False, spatial_merge_size=1)
        for r, c in ((0, 0), (gh // 2, gw // 3), (gh - 1, gw - 1)):
            k = r * gw + c
            print((gh, gw), (r, c), [(int(a), float(b)) for a, b in zip(i[k], w[k])])
    sys.exit()
model, out, paths = sys.argv[2], sys.argv[3], sys.argv[4:]
from transformers.models.inkling2 import modeling_inkling2 as M
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
s = json.load(open(f"{model}/processor_config.json"))["image_processor"]
proc = Inkling2ImageProcessor(**{k: v for k, v in s.items() if k != "image_processor_type"})
stem = lambda p: os.path.splitext(os.path.basename(p))[0]
def pixels(p):
    r = proc(images=[Image.open(p)], return_tensors="pt")
    return r["pixel_values"].float(), r["image_grid_thw"]
bad = 0
if what == "pixels":
    print(f"transformers {transformers.__version__} {type(proc).__name__}")
    for p in paths:
        ref, grid = pixels(p)
        # (a square of 40 x 40 pixels as its 2 x 2 patches of 20 x 20, as the class cuts it)
        n = ref.shape[0]
        ref = ref.reshape(n, 2, 20, 2, 20, 3).transpose(2, 3).reshape(-1)
        g = json.load(open(f"{out}/{stem(p)}.json"))
        raw = np.fromfile(f"{out}/{stem(p)}.patches.bf16", dtype=np.uint16)
        if raw.size != ref.numel():
            print(f"{stem(p)}: FAIL: the processor's grid {grid.tolist()}, {ref.numel()} values; the engine's {g}, {raw.size}")
            bad += 1
            continue
        ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
        same = int((ours == ref.to(torch.bfloat16).float()).sum())
        bad += same != ref.numel()
        im = Image.open(p)
        print(f"{stem(p)}: {im.mode} {im.size}, grid {grid.tolist()}, {g['tokens']} tokens: {same} of {ref.numel()} values the processor's rounded to bf16; "
              f"largest difference from its f32 values {float((ours - ref).abs().max()):.6f}")
else:
    c = Inkling2VisionConfig(**json.load(open(f"{model}/config.json"))["vision_config"])
    c._attn_implementation = "sdpa"
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    w = {}
    with safe_open(f"{model}/tower.safetensors", "pt") as f:
        for k in f.keys():
            w[k] = f.get_tensor(k)
    print(M.Inkling2VisionModel(c))
    ren = [("model.visual.", ""), ("ln_pre.", "pre_layernorm."), ("backbone.", ""), ("ls_1.gamma", "lambda_1"), ("ls_2.gamma", "lambda_2"), ("ln_1.", "layernorm_before."),
           ("ln_2.", "layernorm_after."), ("mlp.c_fc.", "mlp.fc1."), ("mlp.c_proj.", "mlp.fc2."), ("embeddings.position_embedding", "embeddings.position_embedding.weight"),
           ("proj_in.", "merger.linear_1."), ("proj_out.", "merger.linear_2.")]
    for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        v = M.Inkling2VisionModel._from_config(c).to(dtype).eval()
        own = {}
        for k, x in w.items():
            for a, b in ren:
                k = k.replace(a, b)
            own[k] = x.to(dtype)
        have = set(v.state_dict())
        if have != set(own):
            print("class only:", sorted(have - set(own))[:12], "\nrelease only:", sorted(set(own) - have)[:12])
            sys.exit(1)
        v.load_state_dict(own, strict=True)
        for p in paths:
            px, grid = pixels(p)
            with torch.no_grad():
                r = v(px.to(dtype), grid)
            rows = getattr(r, "pooler_output", None)
            rows = (rows if rows is not None else r.last_hidden_state).float().numpy()
            np.save(f"{out}/{stem(p)}.features.{tag}.npy", rows)
            print(stem(p), tag, rows.shape, float(np.abs(rows).max()), flush=True)
sys.exit(bad)
