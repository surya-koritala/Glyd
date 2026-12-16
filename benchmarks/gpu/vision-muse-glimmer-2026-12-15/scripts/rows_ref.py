# Muse Glimmer's release's vision tower, adapter and projection run by transformers 5.18.0's own classes (MuseGlimmerVisionModel, MuseGlimmerVisionAdapter,
# the projection of MuseGlimmerModel.get_image_features), on the CPU, in bf16 and in f32, on each picture as its processor reads it; each picture's rows
# (the projection's output, before the perception norm the text model's embedding norm is) beside the engine's (towercheck --out D: D/NAME.rows.bf16),
# and the rows the text model reads (each normed with no weight). The same script as the Muse Spark record's, read from towerdir.py's file and the
# text model's width (6,656) from the config.
import json, os, sys, numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers.models.muse_glimmer import image_processing_muse_glimmer as ipm
import transformers.models.muse_glimmer.modeling_muse_glimmer as _mm
# (transformers 5.18.0 reads the learned table with the grid's sides as they are; its main branch since, vLLM and SGLang cross them, as the trainer's
# reference does (`meshgrid(pos_h, pos_w, indexing="xy")`): the patch stage is held to the latter, the one change made to the release's class here)
_orig = _mm.MuseGlimmerVisionPatchEmbedder.forward
def _crossed(self, pixel_values, grid_thw=None, **kw):
    return _orig(self, pixel_values, grid_thw[:, [0, 2, 1]], **kw)
_mm.MuseGlimmerVisionPatchEmbedder.forward = _crossed
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionAdapter, MuseGlimmerVisionModel, MuseGlimmerRMSNorm

d, engine_out, pics = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(f"{d}/config.json"))
vc = MuseGlimmerVisionConfig(**{k: v for k, v in cfg["vision_config"].items() if k != "model_type"})
print("the class reads the rotary as", vc.rope_parameters["rope_type"])
vc._attn_implementation = "sdpa"
class A:  # the adapter's config: the wrapper's three keys
    out_hidden_size, projector_hidden_size, projector_hidden_act = cfg["out_hidden_size"], cfg["projector_hidden_size"], cfg["projector_hidden_act"]
w = {}
with safe_open(f"{d}/tower.safetensors", "pt") as f:
    for k in f.keys():
        w[k] = f.get_tensor(k)
W = cfg["text_config"]["hidden_size"]
proj_w = w["model.vision_projection.weight"]
def build(dtype):
    vm = MuseGlimmerVisionModel(vc).eval()
    vm.load_state_dict({k[len("model.vision_tower."):]: v for k, v in w.items() if k.startswith("model.vision_tower.")}, strict=True)
    ad = MuseGlimmerVisionAdapter(A()).eval()
    ad.load_state_dict({k[len("model.vision_adapter."):]: v for k, v in w.items() if k.startswith("model.vision_adapter.")}, strict=True)
    pj = torch.nn.Linear(4096, W, bias=False)
    pj.weight.data = proj_w.clone()
    return vm.to(dtype), ad.to(dtype), pj.to(dtype)
proc = ipm.MuseGlimmerImageProcessor(patch_size=14, temporal_patch_size=2, merge_size=2, max_image_tokens=int(os.environ.get("MOST", "4096")), image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=1)
norm = MuseGlimmerRMSNorm(eps=cfg["text_config"]["rms_norm_eps"], with_scale=False)
models = {t: build(t) for t in (torch.bfloat16, torch.float32)}
def rel(a, b):
    return float((a - b).abs().max() / b.abs().max())
for path in pics:
    name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    img = Image.open(path).convert("RGB")
    r = proc(images=[img], return_tensors="pt")
    pv, grid = r["pixel_values"], r["image_grid_thw"]
    # (the engine's patches beside the processor's, in the blocks' order: bit for bit after bf16)
    t_, gh, gw = grid.tolist()[0]
    order = [(br * 2 + ir) * gw + bc * 2 + ic for br in range(gh // 2) for bc in range(gw // 2) for ir in range(2) for ic in range(2)]
    mine = np.fromfile(f"{engine_out}/{name}.patches.bf16", dtype=np.int16)
    theirs = pv[order].to(torch.bfloat16).view(torch.int16).numpy().reshape(-1)
    same = int((mine == theirs).sum()) if mine.shape == theirs.shape else -1
    print(f"{name}: the engine's patches {mine.size} values, the processor's {theirs.size}, the same bits {same}")
    out = {}
    with torch.no_grad():
        for t, (vm, ad, pj) in models.items():
            x = vm(pixel_values=pv.to(t), grid_thw=grid).last_hidden_state
            out[t] = pj(ad(x)).float()
    eng = torch.from_numpy(np.fromfile(f"{engine_out}/{name}.rows.bf16", dtype=np.int16).astype(np.int32) << 16).view(torch.float32).view(-1, W)
    bf, f32 = out[torch.bfloat16], out[torch.float32]
    nb, nf, ne = [norm(x) for x in (bf, f32, eng)]
    cos = torch.nn.functional.cosine_similarity(ne, nf, dim=-1)
    cb = torch.nn.functional.cosine_similarity(nb, nf, dim=-1)
    ceb = torch.nn.functional.cosine_similarity(ne, nb, dim=-1)
    print(f"{name}: cosines a row: the class's bf16 to its f32 mean {float(cb.mean()):.6f} least {float(cb.min()):.6f}; the engine to the class's bf16 mean {float(ceb.mean()):.6f} least {float(ceb.min()):.6f}")
    # (the tower alone: the engine's rows after its last layer, ln_post and the pixel shuffle made here, against the class's tower output)
    st = torch.from_numpy(np.fromfile(f"{engine_out}/{name}.stage50.bf16", dtype=np.int16).astype(np.int32) << 16).view(torch.float32).view(-1, 1536)
    if st.shape[0] == pv.shape[0]:
        with torch.no_grad():
            vmf = models[torch.float32][0]
            tf = vmf(pixel_values=pv.float(), grid_thw=grid).last_hidden_state
            ln = torch.nn.functional.layer_norm(st, (1536,), vmf.ln_post.weight, vmf.ln_post.bias, 1e-5)
            te = ln.view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)
            ct = torch.nn.functional.cosine_similarity(te, tf, dim=-1)
            print(f"{name}: the tower's output (before the adapter): the engine from the class in f32 {rel(te, tf):.3e}, cosine mean {float(ct.mean()):.6f} least {float(ct.min()):.6f}")
    print(f"{name}: grid {grid.tolist()[0]}, {bf.shape[0]} tokens (the engine's {eng.shape[0]}); the rows: the engine from the class in bf16 {rel(eng, bf):.3e}, "
          f"from the class in f32 {rel(eng, f32):.3e}, the class's bf16 from its f32 {rel(bf, f32):.3e}; normed as the text reads them: the engine from f32 "
          f"{rel(ne, nf):.3e}, the class's bf16 from f32 {rel(nb, nf):.3e}, the rows' mean cosine {float(cos.mean()):.6f} (least {float(cos.min()):.6f})")
