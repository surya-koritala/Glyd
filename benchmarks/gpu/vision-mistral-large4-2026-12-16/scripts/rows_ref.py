# Mistral Large's release's vision tower and projector run on the CPU by transformers 5.18.0's `PixtralVisionModel` and `Mistral3MultiModalProjector`
# (Mistral Large's own `MistralLarge4MultiModalProjector` is Mistral 3's; its module came after 5.18.0), in bf16 and in f32, on each picture as Pixtral's
# processor reads it (`PixtralImageProcessor`, its torchvision resize, with the release's settings and the engine's longest side), beside the engine's
# rows (towercheck --out D: D/NAME.rows.bf16, D/NAME.patches.bf16). The release's q and k are in Mistral's interleaved pairs: permuted for the class's
# rotate_half as transformers' conversion of `mistral_large4` permutes them (`PermuteForRope`).
# usage: rows_ref.py DIR D PICTURE...   (env LONGEST: the longest side the engine reads, its --pixels' square's side; 1024)
import json, os, sys, numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers import PixtralImageProcessor, PixtralVisionConfig, PixtralVisionModel, Mistral3Config
from transformers.models.mistral3.modeling_mistral3 import Mistral3MultiModalProjector

d, engine_out, pics = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(f"{d}/config.json"))
v = {k: x for k, x in cfg["vision_config"].items() if k != "model_type"}
vc = PixtralVisionConfig(**v)
vc._attn_implementation = "sdpa"
mc = Mistral3Config(vision_config=vc.to_dict(), text_config={"model_type": "mistral", "hidden_size": cfg["text_config"]["hidden_size"],
                    "rms_norm_eps": cfg["text_config"].get("rms_norm_eps", 1e-5)}, spatial_merge_size=cfg.get("spatial_merge_size", 2),
                    projector_hidden_act=cfg.get("projector_hidden_act", "gelu"), multimodal_projector_bias=cfg.get("multimodal_projector_bias", False))
heads, hidden = vc.num_attention_heads, vc.hidden_size
w = {}
with safe_open(f"{d}/tower.safetensors", "pt") as f:
    for k in f.keys():
        w[k] = f.get_tensor(k)


def permute(t):
    half = t.shape[0] // heads // 2
    return t.view(heads, half, 2, t.shape[1]).transpose(1, 2).reshape(t.shape[0], t.shape[1])


tower, proj = {}, {}
for k, x in w.items():
    if k.startswith("vision_encoder."):
        n = k[len("vision_encoder."):]
        if ".attention.wq." in n or ".attention.wk." in n:
            x = permute(x)
        for a, b in [(".attention.wq.", ".attention.q_proj."), (".attention.wk.", ".attention.k_proj."), (".attention.wv.", ".attention.v_proj."),
                     (".attention.wo.", ".attention.o_proj."), (".feed_forward.w1.", ".feed_forward.gate_proj."), (".feed_forward.w2.", ".feed_forward.down_proj."),
                     (".feed_forward.w3.", ".feed_forward.up_proj.")]:
            n = n.replace(a, b)
        tower[n] = x
    else:
        n = k.replace("pre_mm_projector_norm.", "norm.").replace("vision_language_adapter.w_in.", "linear_1.").replace("vision_language_adapter.w_out.", "linear_2.")
        proj[n] = x


def build(dtype):
    t = PixtralVisionModel(vc).eval()
    t.load_state_dict(tower, strict=True)
    p = Mistral3MultiModalProjector(mc).eval()
    p.load_state_dict(proj, strict=True)
    return t.to(dtype), p.to(dtype)


pc = json.load(open(f"{d}/processor_config.json"))
ip = pc["image_processor"]
longest = min(ip["size"]["longest_edge"], int(os.environ.get("LONGEST", "1024")))
merge = cfg.get("spatial_merge_size", 2)
proc = PixtralImageProcessor(patch_size={"height": ip["patch_size"] * merge, "width": ip["patch_size"] * merge}, size={"longest_edge": longest},
                             image_mean=ip["image_mean"], image_std=ip["image_std"], resample=ip["resample"], do_pad=False)
models = {t: build(t) for t in (torch.bfloat16, torch.float32)}
P = vc.patch_size
for path in pics:
    name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    img = Image.open(path).convert("RGB")
    r = proc(images=[img], return_tensors="pt")
    pv, sizes = r["pixel_values"], r["image_sizes"]
    H, W = [int(x) for x in sizes[0]]
    gh, gw = H // P, W // P
    # (the processor's pixels cut into patches in the engine's blocks' order, each patch channel, row, column)
    patches = pv[0, :, :H, :W].reshape(3, gh, P, gw, P).permute(1, 3, 0, 2, 4)
    order = [(br * merge + ir, bc * merge + ic) for br in range(gh // merge) for bc in range(gw // merge) for ir in range(merge) for ic in range(merge)]
    theirs = torch.stack([patches[a, b] for a, b in order]).reshape(-1).to(torch.bfloat16).view(torch.int16).numpy()
    mine = np.fromfile(f"{engine_out}/{name}.patches.bf16", dtype=np.int16)
    same = int((mine == theirs).sum()) if mine.shape == theirs.shape else -1
    print(f"{name}: {W} x {H} pixels, {gh} x {gw} patches; the engine's patches {mine.size} values, the processor's {theirs.size}, the same bits {same}")
    out = {}
    with torch.no_grad():
        for t, (tm, pm) in models.items():
            hs = tm(pv.to(t), image_sizes=sizes).last_hidden_state
            out[t] = pm(hs.squeeze(0), sizes).float()
    D = out[torch.float32].shape[-1]
    eng = torch.from_numpy(np.fromfile(f"{engine_out}/{name}.rows.bf16", dtype=np.int16).astype(np.int32) << 16).view(torch.float32).view(-1, D)
    bf, f32 = out[torch.bfloat16], out[torch.float32]
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
    print(f"{name}: {bf.shape[0]} rows (the engine's {eng.shape[0]}); cosine a row to the class in f32: the engine mean {float(cos(eng, f32).mean()):.6f} least {float(cos(eng, f32).min()):.6f}, "
          f"the class's bf16 mean {float(cos(bf, f32).mean()):.6f} least {float(cos(bf, f32).min()):.6f}; the engine to the class's bf16 mean {float(cos(eng, bf).mean()):.6f}; "
          f"largest difference: the engine from f32 {rel(eng, f32):.3e}, the class's bf16 from f32 {rel(bf, f32):.3e}")
