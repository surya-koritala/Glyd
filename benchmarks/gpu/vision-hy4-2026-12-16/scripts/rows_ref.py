# Hy4's release's vision tower and merger run on the CPU by transformers 5.18.0's HunYuan-VL vision classes, with the two parts transformers' hy_v4_vl
# (added after 5.18.0) changes made here as that module states them: the learned table resized with scale_factor (size + 0.1) / edge, and the merger of
# Hy4 (its RMS norm, the 2 x 2 convolution into the text's width, the activation, the 1 x 1 convolution, a line-end row after each row of blocks; no
# MLP, no image begin, end or separator rows). In bf16 and in f32, on each picture as the processor reads it (Qwen2-VL's processor with Hy4's settings:
# the same resize arithmetic, bicubic, and the same pixels a patch; its patches in blocks, which are turned to the row order the tower reads), beside the
# engine's rows (towercheck --out D: D/NAME.rows.bf16, D/NAME.patches.bf16).
# usage: rows_ref.py DIR D PICTURE...   (env PIXELS: the most pixels an image is resized to, the engine's --pixels; 1048576)
import json, os, sys, numpy as np, torch
from PIL import Image
from safetensors import safe_open
from transformers import Qwen2VLImageProcessor
from transformers.models.hunyuan_vl.configuration_hunyuan_vl import HunYuanVLVisionConfig
from transformers.models.hunyuan_vl import modeling_hunyuan_vl as hv
from transformers.activations import ACT2FN

d, engine_out, pics = sys.argv[1], sys.argv[2], sys.argv[3:]
cfg = json.load(open(f"{d}/config.json"))
v = cfg["vision_config"]
vc = HunYuanVLVisionConfig(**{k: x for k, x in v.items() if k != "model_type"})
vc._attn_implementation = "sdpa"
W = v["out_hidden_size"]


def interpolate_pos_encoding(self, embeddings, height, width):
    t = self.position_embedding.weight[1:, :].reshape(1, self.position_edge, self.position_edge, self.embed_dim).permute(0, 3, 1, 2).float()
    t = torch.nn.functional.interpolate(t, scale_factor=((int(height) + 0.1) / self.position_edge, (int(width) + 0.1) / self.position_edge), mode="bilinear", align_corners=False)
    return t.permute(0, 2, 3, 1).reshape(1, -1, self.embed_dim).to(embeddings.dtype)


hv.HunYuanVLVisionPatchEmbed.interpolate_pos_encoding = interpolate_pos_encoding


class Merger(torch.nn.Module):
    def __init__(self, c):
        super().__init__()
        m = c.spatial_merge_size
        self.proj_conv = torch.nn.Conv2d(c.hidden_size, c.hidden_size * m * m, kernel_size=m, stride=m)
        self.proj_act = ACT2FN[c.hidden_act]
        self.proj_out = torch.nn.Conv2d(c.hidden_size * m * m, W, kernel_size=1)
        self.image_newline = torch.nn.Parameter(torch.empty(W))
        self.before_rms = hv.HunYuanVLRMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def forward(self, x, size):
        x = self.before_rms(x)
        x = x.reshape(-1, *size, x.shape[-1]).permute(0, 3, 1, 2)
        x = self.proj_out(self.proj_act(self.proj_conv(x)))
        b, ch, h, w = x.shape
        x = torch.cat([x, self.image_newline.reshape(1, ch, 1, 1).expand(b, ch, h, 1).to(x.dtype)], dim=-1)
        return x.reshape(b, ch, -1).permute(0, 2, 1).reshape(1, -1, ch)


hv.HunYuanVLVisionPatchMerger = Merger
# (the class's weight initialiser knows HunYuan-VL's merger, not Hy4's; every weight is the release's, loaded after it)
_init = hv.HunYuanVLPreTrainedModel._init_weights
hv.HunYuanVLPreTrainedModel._init_weights = lambda self, m: None if isinstance(m, Merger) else _init(self, m)
w = {}
with safe_open(f"{d}/tower.safetensors", "pt") as f:
    for k in f.keys():
        w[k] = f.get_tensor(k)
# (the release's names as transformers' conversion of hy_v4_vl renames them)
ren = {"mlp.dense_h_to_4h": "mlp.fc1", "mlp.dense_4h_to_h": "mlp.fc2", "input_layernorm": "layer_norm1", "post_attention_layernorm": "layer_norm2",
       "perceive.norm": "patch_merger.before_rms", "perceive.proj.0": "patch_merger.proj_conv", "perceive.proj.2": "patch_merger.proj_out",
       "perceive.image_newline": "patch_merger.image_newline"}


def renamed(k):
    k = k[len("vit."):]
    for a, b in ren.items():
        k = k.replace(a, b)
    return k


def build(dtype):
    vm = hv.HunYuanVLVisionTransformer(vc).eval()
    vm.load_state_dict({renamed(k): x for k, x in w.items()}, strict=True)
    return vm.to(dtype)


most = int(os.environ.get("PIXELS", str(1 << 20)))
proc = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=1, min_pixels=4096, max_pixels=most, image_mean=[0.5] * 3, image_std=[0.5] * 3)
models = {t: build(t) for t in (torch.bfloat16, torch.float32)}
for path in pics:
    name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    img = Image.open(path).convert("RGB")
    r = proc(images=[img], return_tensors="pt")
    pv, grid = r["pixel_values"], r["image_grid_thw"]
    t_, gh, gw = grid.tolist()[0]
    mine = np.fromfile(f"{engine_out}/{name}.patches.bf16", dtype=np.int16)
    theirs = pv.to(torch.bfloat16).view(torch.int16).numpy().reshape(-1)
    same = int((mine == theirs).sum()) if mine.shape == theirs.shape else -1
    print(f"{name}: the engine's patches {mine.size} values, the processor's {theirs.size}, the same bits {same}")
    # (the blocks' order to the tower's row order)
    order = [0] * (gh * gw)
    i = 0
    for br in range(gh // 2):
        for bc in range(gw // 2):
            for ir in range(2):
                for ic in range(2):
                    order[(br * 2 + ir) * gw + bc * 2 + ic] = i
                    i += 1
    raster = pv[order]
    out = {}
    with torch.no_grad():
        for t, vm in models.items():
            out[t] = vm(raster.to(t), grid_thw=grid).pooler_output.reshape(-1, W).float()
    eng = torch.from_numpy(np.fromfile(f"{engine_out}/{name}.rows.bf16", dtype=np.int16).astype(np.int32) << 16).view(torch.float32).view(-1, W)
    bf, f32 = out[torch.bfloat16], out[torch.float32]
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
    print(f"{name}: grid {[t_, gh, gw]}, {bf.shape[0]} rows (the engine's {eng.shape[0]}); cosine a row to the class in f32: the engine mean {float(cos(eng, f32).mean()):.6f} least {float(cos(eng, f32).min()):.6f}, "
          f"the class's bf16 mean {float(cos(bf, f32).mean()):.6f} least {float(cos(bf, f32).min()):.6f}; the engine to the class's bf16 mean {float(cos(eng, bf).mean()):.6f}; "
          f"largest difference: the engine from f32 {rel(eng, f32):.3e}, the class's bf16 from f32 {rel(bf, f32):.3e}")
