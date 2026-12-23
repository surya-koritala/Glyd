#!/usr/bin/env python3
"""MiniMax-M3.1's image tower in transformers' own classes on the CPU, beside the engine's.
  mm31_ref.py pixels DIR OUT IMAGE...   the processor's pixels (MiniMaxM3VLImageProcessor at the release's settings) against NAME.patches.bf16
  mm31_ref.py rows DIR OUT IMAGE...     the rows for the text in bf16 and in f32 (NAME.features.{bf16,f32}.npy): MiniMaxM3VLVisionModel, then
                                        MiniMaxM3VLMultiModalProjector
DIR holds the release's config, its processor's settings and the tensors of its tower. No code of the release's repository is run."""
import json, os, sys, types
import numpy as np, torch, transformers
from PIL import Image
from safetensors import safe_open
from transformers.models.minimax_m3_vl import modeling_minimax_m3_vl as M
from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLVisionConfig
from transformers.models.minimax_m3_vl.image_processing_minimax_m3_vl import MiniMaxM3VLImageProcessor

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
what, model, out, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
s = json.load(open(f"{model}/preprocessor_config.json"))
proc = MiniMaxM3VLImageProcessor(size=s.get("size"), image_mean=s["image_mean"], image_std=s["image_std"], patch_size=s["patch_size"])
stem = lambda p: os.path.splitext(os.path.basename(p))[0]
def pixels(p):
    r = proc(images=[Image.open(p).convert("RGB")], return_tensors="pt")
    return r["pixel_values"].float(), r["image_grid_thw"]
bad = 0
if what == "pixels":
    print(f"transformers {transformers.__version__} {type(proc).__name__}, {proc.size}")
    for p in paths:
        ref, grid = pixels(p)
        g = json.load(open(f"{out}/{stem(p)}.json"))
        raw = np.fromfile(f"{out}/{stem(p)}.patches.bf16", dtype=np.uint16)
        if raw.size != ref.numel():
            print(f"{stem(p)}: FAIL: the processor's grid {grid.tolist()}, {ref.numel()} values; the engine's {g}, {raw.size}")
            bad += 1
            continue
        ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
        want = ref.reshape(-1)
        same = int((ours == want.to(torch.bfloat16).float()).sum())
        bad += same != want.numel()
        im = Image.open(p)
        print(f"{stem(p)}: {im.mode} {im.size}, grid {grid.tolist()}, {g['tokens']} tokens: {same} of {want.numel()} values the processor's rounded to bf16; "
              f"largest difference from its f32 values {float((ours - want).abs().max()):.6f}")
else:
    c = json.load(open(f"{model}/config.json"))
    v = c["vision_config"]
    cfg = MiniMaxM3VLVisionConfig(**{k: v[k] for k in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "patch_size", "layer_norm_eps")})
    cfg._attn_implementation = "sdpa"
    text = types.SimpleNamespace(hidden_size=c["text_config"]["hidden_size"])
    whole = types.SimpleNamespace(text_config=text, vision_config=cfg, projector_hidden_size=c["projector_hidden_size"], merged_hidden_size=4 * text.hidden_size)
    ren = [("vision_tower.vision_model.embeddings.patch_embedding.", "embeddings.proj."), ("vision_tower.vision_model.encoder.layers.", "layers."),
           ("vision_tower.vision_model.pre_layrnorm.", "pre_layrnorm."), ("patch_merge_mlp.linear_", "multi_modal_projector.merge_linear_")]
    tower, proj = {}, {}
    with safe_open(f"{model}/tower.safetensors", "pt") as f:
        for k in f.keys():
            n = k
            for a, b in ren:
                n = n.replace(a, b)
            (proj if n.startswith("multi_modal_projector.") else tower)[n.removeprefix("multi_modal_projector.")] = f.get_tensor(k)
    for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        t, j = M.MiniMaxM3VLVisionModel._from_config(cfg).to(dtype).eval(), M.MiniMaxM3VLMultiModalProjector(whole).to(dtype).eval()
        for x, own in ((t, tower), (j, proj)):
            missing, unexpected = x.load_state_dict({k: y.to(dtype) for k, y in own.items()}, strict=False)
            assert not [k for k in missing if "inv_freq" not in k] and not unexpected, (missing[:8], unexpected[:8])
        for p in paths:
            px, grid = pixels(p)
            with torch.no_grad():
                rows = j(t(px.to(dtype), grid).last_hidden_state.squeeze(0)).float().numpy()
            np.save(f"{out}/{stem(p)}.features.{tag}.npy", rows)
            print(stem(p), tag, rows.shape, float(np.abs(rows).max()), flush=True)
sys.exit(bad)
