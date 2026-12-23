#!/usr/bin/env python3
"""dots3.note's image tower in transformers' own classes on the CPU, beside the engine's.
  dots_ref.py pixels DIR OUT IMAGE...   the processor's pixels (Qwen2VLImageProcessor at the release's settings) against NAME.patches.bf16
  dots_ref.py rows DIR OUT IMAGE...     the rows for the text in bf16 and in f32 (NAME.features.{bf16,f32}.npy): Dots3NoteVisionModel
DIR holds the release's config, its processor's settings and the tensors of its vision encoder. No code of the release's repository is run."""
import gc, json, os, re, sys
import numpy as np, torch, transformers
from PIL import Image
from safetensors import safe_open
from transformers.models.dots3_note import modeling_dots3_note as M
from transformers.models.dots3_note.configuration_dots3_note import Dots3NoteVisionConfig
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
what, model, out, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
f = next(p for p in ("preprocessor_config.json", "processor_config.json") if os.path.exists(f"{model}/{p}"))
s = json.load(open(f"{model}/{f}"))
s = s.get("image_processor", s)
s = s.get("vision_config", s)
# (vLLM resizes with Pillow, as this class does; BACKEND=torchvision takes the other class, whose resize differs in a few values)
kind = Qwen2VLImageProcessor if os.environ.get("BACKEND") == "torchvision" else Qwen2VLImageProcessorPil
proc = kind(size={"shortest_edge": s["min_pixels"], "longest_edge": min(s["max_pixels"], 1 << 20)}, image_mean=s["image_mean"], image_std=s["image_std"],
                             patch_size=s["patch_size"], temporal_patch_size=s["temporal_patch_size"], merge_size=s["merge_size"])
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
    c = json.load(open(f"{model}/config.json"))["vision_config"]
    cfg = Dots3NoteVisionConfig(**{k: v for k, v in c.items() if k != "model_type"})
    cfg._attn_implementation = "sdpa"
    # (transformers' own renaming of the release's names: conversion_mapping.py "dots3_note_vision_encoder")
    ren = [(r"^vision_encoder\.", ""), (r"^post_trunk_norm\.", "norm."), (r"^adapter\.", "merger."), (r"(blocks\.\d+)\.norm_1\.", r"\1.norm1."), (r"(blocks\.\d+)\.norm_2\.", r"\1.norm2."),
           (r"(blocks\.\d+\.mlp)\.fc1\.", r"\1.gate_proj."), (r"(blocks\.\d+\.mlp)\.fc2\.", r"\1.down_proj."), (r"(blocks\.\d+\.mlp)\.fc3\.", r"\1.up_proj."),
           (r"\.mlp\.gate_weight", ".mlp.gate.weight"), (r"\.mlp\.router_bias", ".mlp.e_score_correction_bias")]
    for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        own, parts = {}, {}
        with safe_open(f"{model}/tower.safetensors", "pt") as f:
            for k in f.keys():
                n = k
                for a, b in ren:
                    n = re.sub(a, b, n)
                x = f.get_tensor(k)
                x = x if x.dtype == torch.float32 and "bias" in n and "score" in n else x.to(dtype)
                m = re.match(r"(.*\.mlp\.experts)\.(\d+)\.fc([123])\.weight", n)
                if m:
                    parts.setdefault(m[1], {})[(int(m[2]), int(m[3]))] = x
                else:
                    own[n] = x
        for p, d in parts.items():
            count = 1 + max(e for e, _ in d)
            own[f"{p}.gate_up_proj"] = torch.stack([torch.cat([d[(e, 1)], d[(e, 3)]]) for e in range(count)])
            own[f"{p}.down_proj"] = torch.stack([d[(e, 2)] for e in range(count)])
            d.clear()
        with torch.device("meta"):
            v = M.Dots3NoteVisionModel(cfg)
        missing, unexpected = v.load_state_dict(own, strict=False, assign=True)
        assert not unexpected and all("inv_freq" in k for k in missing), (missing[:8], unexpected[:8])
        # (what a meta model's rotary holds is made again off it)
        v.rotary_pos_emb = M.Dots3NoteVisionRotaryEmbedding(cfg)
        v.eval()
        assert not [k for k, x in list(v.named_parameters()) + list(v.named_buffers()) if x.is_meta]
        for p in paths:
            px, grid = pixels(p)
            with torch.no_grad():
                rows = v(px.to(dtype), grid).pooler_output.float().numpy()
            np.save(f"{out}/{stem(p)}.features.{tag}.npy", rows)
            print(stem(p), tag, rows.shape, float(np.abs(rows).max()), flush=True)
        del v, own, parts
        gc.collect()
sys.exit(bad)
