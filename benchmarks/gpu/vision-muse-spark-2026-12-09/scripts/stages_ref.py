# The class's tower stage by stage (f32, CPU) beside the engine's stages (towercheck --out: NAME.stageI.bf16, the blocks' order).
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
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerVisionModel
from transformers.vision_utils import get_vision_window_index
d, eo, path = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = json.load(open(f"{d}/config.json"))
vc = MuseGlimmerVisionConfig(**{k: v for k, v in cfg["vision_config"].items() if k != "model_type"})
vc._attn_implementation = "eager"
vm = MuseGlimmerVisionModel(vc).eval()
with safe_open(f"{d}/model-00065-of-00065.safetensors", "pt") as f:
    vm.load_state_dict({k[len("model.vision_tower."):]: f.get_tensor(k) for k in f.keys() if k.startswith("model.vision_tower.")})
vm = vm.float()
proc = ipm.MuseGlimmerImageProcessor(patch_size=14, temporal_patch_size=2, merge_size=2, max_image_tokens=4096, image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=1)
r = proc(images=[Image.open(path).convert("RGB")], return_tensors="pt")
pv, grid = r["pixel_values"].float(), r["image_grid_thw"]
_, gh, gw = grid.tolist()[0]
wi, _ = get_vision_window_index(grid, spatial_merge_size=1, window_size=vm.window_size, patch_size=14)
back = torch.argsort(wi)
order = [(br * 2 + ir) * gw + bc * 2 + ic for br in range(gh // 2) for bc in range(gw // 2) for ir in range(2) for ic in range(2)]
seen = {}
def hook(i):
    def f(m, a, out):
        seen[i] = (out[0] if isinstance(out, tuple) else out).detach()
    return f
for i, layer in enumerate(vm.layers):
    layer.register_forward_hook(hook(i + 1))
vm.layers[0].register_forward_pre_hook(lambda m, a, kw: seen.__setitem__(0, (a[0] if a else kw["hidden_states"]).detach()) or None, with_kwargs=True)
with torch.no_grad():
    vm(pixel_values=pv, grid_thw=grid)
name = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
for i in [0, 1, 2, 3, 4, 8, 16, 32, 50]:
    x = seen[i][back][order]
    e = torch.from_numpy(np.fromfile(f"{eo}/{name}.stage{i}.bf16", dtype=np.int16).astype(np.int32) << 16).view(torch.float32).view(-1, 1536)
    c = torch.nn.functional.cosine_similarity(e, x, dim=-1)
    print(f"stage {i}: {float((e - x).abs().max() / x.abs().max()):.3e}, cosine mean {float(c.mean()):.6f} least {float(c.min()):.6f}")
