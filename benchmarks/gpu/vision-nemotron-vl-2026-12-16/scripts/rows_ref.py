# The release's tower and projector by transformers' classes (RadioModel, NemotronH_Omni_Reasoning_V3MultiModalProjector, the class's final LayerNorm and
# pixel shuffle), in bf16 and in f32, on the engine's own pixel patches (towercheck --out), against the engine's rows for the text; and the pixel tensor of
# the release's own processor (its image_processing_nemotron_h_omni.py, beside the release) and of transformers' against the engine's.
# usage: rows_ref.py DIR OUT PICTURE...   (DIR: towerdir.py's, with the release's image_processing_nemotron_h_omni.py; OUT: towercheck --out's)
import json, sys, importlib.util
import numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers import RadioConfig, RadioModel
from transformers.models.nemotron_h_omni.modeling_nemotron_h_omni import NemotronH_Omni_Reasoning_V3MultiModalProjector
from transformers.models.nemotron_h_omni.image_processing_nemotron_h_omni import NemotronH_Omni_Reasoning_V3ImageProcessor as TfProcessor

d, out, pictures = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(f"{d}/config.json"))
pre = json.load(open(f"{d}/preprocessor_config.json"))
torch.set_num_threads(16)
spec = importlib.util.spec_from_file_location("release_processor", f"{d}/image_processing_nemotron_h_omni.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)
# (the engine's top of 1,048,576 pixels: 4,096 patches of 16 at most; every picture here is under it, so the release's own budget is the same)
release = rp.NemotronH_Omni_Reasoning_V3ImageProcessor(**{k: v for k, v in pre.items() if k not in ("auto_map", "image_processor_type")})
tf = TfProcessor(**{k: v for k, v in pre.items() if k not in ("auto_map", "image_processor_type", "video_maintain_aspect_ratio", "video_target_num_patches")})
vc = {k: v for k, v in cfg["vision_config"].items() if k not in ("args",)}
f = safe_open(f"{d}/tower.safetensors", "pt")
w = {k: f.get_tensor(k) for k in f.keys()}
pfx = "vision_model.radio_model."


def load(dtype):
    m = RadioModel(RadioConfig(**vc)).eval()
    sd = {}
    for k, v in w.items():
        if not k.startswith(pfx):
            continue
        n = k[len(pfx) :]
        n = n.replace("model.patch_generator.embedder", "embeddings.patch_projection").replace("model.patch_generator.video_embedder", "embeddings.video_patch_projection")
        n = n.replace("model.patch_generator.pos_embed", "embeddings.position_embedding").replace("model.patch_generator.cls_token.token", "embeddings.cls_register_token")
        n = n.replace("model.blocks", "encoder.layer").replace("attn.proj", "attention.o_proj")
        if "attn.qkv" in n:
            q, kk, vv = v.chunk(3, 0)
            for a, t in zip(("q_proj", "k_proj", "v_proj"), (q, kk, vv)):
                sd[n.replace("attn.qkv", f"attention.{a}")] = t
            continue
        sd[n] = v
    sd["summary_idxs"] = w["vision_model.summary_idxs"]
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert all("layer_scale" in x for x in missing) and not unexpected, (missing, unexpected)
    m.make_preprocessor_external()
    p = NemotronH_Omni_Reasoning_V3MultiModalProjector(vc["hidden_size"] * 4, cfg["projector_hidden_size"], w["mlp1.3.weight"].shape[0]).eval()
    p.load_state_dict({"layer_norm.weight": w["mlp1.0.weight"], "linear_1.weight": w["mlp1.1.weight"], "linear_2.weight": w["mlp1.3.weight"]})
    ln = torch.nn.LayerNorm(vc["hidden_size"], eps=vc["layer_norm_eps"]).eval()
    ln.load_state_dict({"weight": w["vision_projector.vision_final_layernorm.weight"], "bias": w["vision_projector.vision_final_layernorm.bias"]})
    return m.to(dtype), p.to(dtype), ln.to(dtype)


def shuffle(x):  # the class's pixel shuffle (v2), x [1, h, w, c]
    b, wd, ht, c = x.size()
    x = x.view(b, wd, ht // 2, c * 2).transpose(1, 2).contiguous().view(b, ht // 2, wd // 2, c * 4)
    return x.transpose(1, 2).contiguous()


def rows(models, px, gh, gw, dtype):
    m, p, ln = models
    with torch.no_grad():
        o = m(px.to(dtype), image_grid_hw=torch.tensor([[gh, gw]]))
        feat = ln(o.features)
        return p(shuffle(feat.view(1, gh, gw, -1)).flatten(0, 2)).float()


def bf(path, n=None):
    a = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
    return torch.from_numpy(a.view(np.float32).copy())


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=-1)


def block_order(t, gh, gw, dim):  # [gh gw, dim] in row-major patch order -> the blocks' order
    return t.view(gh // 2, 2, gw // 2, 2, dim).permute(0, 2, 1, 3, 4).reshape(gh * gw, dim)


m16, m32 = load(torch.bfloat16), load(torch.float32)
for pic in pictures:
    name = pic.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    g = json.load(open(f"{out}/{name}.json"))
    gh, gw = g["grid_thw"][1], g["grid_thw"][2]
    eng_px = bf(f"{out}/{name}.patches.bf16").view(gh * gw, -1)
    img = Image.open(pic).convert("RGB")
    for label, proc in (("the release's processor", release), ("transformers' processor", tf)):
        pv = proc(images=[img], return_tensors="pt")["pixel_values"]
        if pv.dim() == 4:  # (1, 3, H, W): the release's; cut into patches channel-major, row-major
            pv = pv[0].view(3, gh, 16, gw, 16).permute(1, 3, 0, 2, 4).reshape(gh * gw, 768)
        pb = block_order(pv.to(torch.bfloat16).float(), gh, gw, 768)
        same = int((pb.view(-1).view(torch.int32) == eng_px.view(-1).view(torch.int32)).sum())
        print(f"{name}: {gh} x {gw} patches; {label}'s pixels in bf16: {same} of {pb.numel()} the engine's bits, max difference {float((pb - eng_px).abs().max()):.3e}")
    if not __import__("os").path.exists(f"{out}/{name}.rows.bf16"):
        continue
    # (the engine's patches back to row-major for the class)
    rm = eng_px.view(gh // 2, gw // 2, 2, 2, 768).permute(0, 2, 1, 3, 4).reshape(gh * gw, 768)
    r16, r32 = rows(m16, rm, gh, gw, torch.bfloat16), rows(m32, rm, gh, gw, torch.float32)
    eng = bf(f"{out}/{name}.rows.bf16").view(r32.shape)
    c_eng, c_16, c_e16 = cos(eng, r32), cos(r16, r32), cos(eng, r16)
    print(
        f"{name}: {r32.shape[0]} rows; mean cosine to the class in f32: the engine {c_eng.mean():.4f}, the class in bf16 {c_16.mean():.4f}; "
        f"least: the engine {c_eng.min():.4f}, the class in bf16 {c_16.min():.4f}; the engine to the class in bf16: mean {c_e16.mean():.4f}, least {c_e16.min():.4f}"
    )
