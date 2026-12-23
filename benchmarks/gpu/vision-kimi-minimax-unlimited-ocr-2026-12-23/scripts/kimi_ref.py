#!/usr/bin/env python3
"""Kimi-K3's image tower beside the engine's, on the CPU.
  kimi_ref.py pixels DIR OUT IMAGE...   an image's pixels as the release's processor's settings make them (preprocessor_config.json's media_proc_cfg), written
                                        here with Pillow and NumPy from its steps, against NAME.patches.bf16 (`towercheck --patches=1 --out OUT`)
  kimi_ref.py rows DIR OUT IMAGE...     the tower's rows for the text in bf16 and in f32 (NAME.features.{bf16,f32}.npy) by SGLang's classes
                                        (KIMI_VL: its srt/models/kimi_k3_vl.py; KimiK3VisionTower, KimiK3MultiModalProjector), its own attention kernels'
                                        modules replaced by names, since on a CPU the file runs torch's scaled_dot_product_attention
DIR holds the release's config, its processor's settings and the tensors of its tower. No code of the release's repository is run."""
import dataclasses, importlib.util, json, math, os, sys, types
import numpy as np, torch
from PIL import Image
from safetensors import safe_open

torch.set_num_threads(int(os.environ.get("THREADS", "8")))
what, model, out, paths = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
m = json.load(open(f"{model}/preprocessor_config.json"))["media_proc_cfg"]
P, B = m["patch_size"], m["patch_size"] * m["merge_kernel_size"]
stem = lambda p: os.path.splitext(os.path.basename(p))[0]


def pixels(path):
    im = Image.open(path)
    w, h = im.size
    side = m["patch_limit_on_one_side"] * P
    k = min(1.0, math.sqrt(m["in_patch_limit"] / (max(1.0, w // P) * max(1.0, h // P))), side / w, side / h)
    nw, nh = min(max(1, int(w * k)), side), min(max(1, int(h * k)), side)
    clear = im.mode != "RGB" and ("A" in im.getbands() or "transparency" in im.info)
    im = im.convert("RGBA" if clear else "RGB").resize((nw, nh), Image.Resampling.BICUBIC)
    a = np.asarray(im)
    if clear:
        t = m["transparent_bg_config"]
        q, white, gray = t["chessboard_square_size"], t["chessboard_white_value"], t["chessboard_gray_value"]
        y, x = np.mgrid[0:nh, 0:nw]
        odd = (y // q + x // q) % 2 == (1 if t["chessboard_square_on_top_left"] else 0)
        bg = np.where(odd, gray, white)[..., None]
        al = (a[..., 3].astype(np.float32) / 255.0)[..., None]
        a = (al * a[..., :3] + (1 - al) * bg).astype(np.uint8)
    a = np.pad(a, ((0, -nh % B), (0, -nw % B), (0, 0)))
    x = (a / 255.0).astype(np.float32)
    x -= np.array(m["image_mean"])
    x *= 1.0 / np.array(m["image_std"])
    H, W = a.shape[:2]
    x = x.reshape(H // P, P, W // P, P, 3).transpose(0, 2, 4, 1, 3).reshape(-1, 3, P, P)
    return torch.from_numpy(x.copy()), [1, H // P, W // P], im.mode


def classes():
    """SGLang's file with the modules it imports named here."""
    def mod(name, **kw):
        x = types.ModuleType(name)
        x.__dict__.update(kw)
        sys.modules[name] = x
    for n in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.kernels.ops.attention", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.attention",
              "sglang.srt.models", "sglang.srt.multimodal"):
        mod(n)
    no = lambda *a, **k: False
    mod("sglang.kernels.ops.attention.vision_rope", apply_fused_qk_complex_rope=None, can_use_fused_qk_complex_rope=no, precompile_fused_qk_complex_rope=no)
    mod("sglang.srt.environ", envs=None)

    @dataclasses.dataclass
    class Meta:
        cu_seqlens: torch.Tensor
        max_seqlen: int
    prep = lambda cu, device=None, **k: Meta(cu, int((cu[1:] - cu[:-1]).max()))
    mod("sglang.srt.layers.attention.vision", FLASHINFER_WORKSPACE_SIZE_BYTES=0, QKV_BACKEND_IMPL={"sdpa": None}, VisionAttentionMetadata=Meta,
        prepare_flashinfer_cudnn_vision_attention_metadata=prep, prepare_vision_attention_metadata=prep)

    def merger(x, grid_thws, merge_kernel_size=(2, 2), *, grid_thw_list=None):
        # (of pictures: one frame, a block's rows side by side)
        outs, at, (kh, kw) = [], 0, merge_kernel_size
        for t, h, w in (grid_thws.tolist() if grid_thw_list is None else grid_thw_list):
            assert t == 1
            s = x[at:at + h * w].view(h // kh, kh, w // kw, kw, -1).permute(0, 2, 1, 3, 4)
            outs.append(s.reshape(h // kh * (w // kw), kh * kw, x.size(-1)))
            at += h * w
        return outs
    mod("sglang.srt.models.kimi_vl_moonvit", tpool_patch_merger=merger)
    mod("sglang.srt.multimodal.mm_utils", concat_or_single=lambda t, dim=0: t[0] if len(t) == 1 else torch.cat(t, dim=dim))

    mod("sglang.srt.runtime_context", get_mm=lambda: types.SimpleNamespace(mm_attention_backend="sdpa"))
    mod("sglang.srt.utils", get_bool_env_var=no, is_hip=no, print_info_once=lambda *a: None)
    spec = importlib.util.spec_from_file_location("kimi_k3_vl", os.environ["KIMI_VL"])
    x = importlib.util.module_from_spec(spec)
    sys.modules["kimi_k3_vl"] = x
    spec.loader.exec_module(x)
    return x


bad = 0
if what == "pixels":
    for p in paths:
        ref, grid, mode = pixels(p)
        g = json.load(open(f"{out}/{stem(p)}.json"))
        raw = np.fromfile(f"{out}/{stem(p)}.patches.bf16", dtype=np.uint16)
        if raw.size != ref.numel():
            print(f"{stem(p)}: FAIL: the processor's grid {grid}, {ref.numel()} values; the engine's {g}, {raw.size}")
            bad += 1
            continue
        ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
        # (the processor's patches are in the rows' order and its merger takes the blocks out of them; the engine's are in the blocks' order from the start)
        (_, gh, gw), k = grid, m["merge_kernel_size"]
        order = torch.arange(gh * gw).view(gh // k, k, gw // k, k).permute(0, 2, 1, 3).reshape(-1)
        want = ref[order].reshape(-1)
        same = int((ours == want.to(torch.bfloat16).float()).sum())
        bad += same != want.numel()
        print(f"{stem(p)}: {mode} {Image.open(p).size}, grid {grid}, {g['tokens']} tokens: {same} of {want.numel()} values the processor's rounded to bf16; "
              f"largest difference from its f32 values {float((ours - want).abs().max()):.6f}")
else:
    K = classes()
    v = json.load(open(f"{model}/config.json"))["vision_config"]
    cfg = types.SimpleNamespace(**v)
    tower, proj = {}, {}
    with safe_open(f"{model}/tower.safetensors", "pt") as f:
        for k in f.keys():
            (tower if k.startswith("vision_tower.") else proj)[k.split(".", 1)[1]] = f.get_tensor(k)
    for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
        t, j = K.KimiK3VisionTower(cfg).to(dtype).eval(), K.KimiK3MultiModalProjector(cfg).to(dtype).eval()
        for x, own in ((t, tower), (j, proj)):
            missing, unexpected = x.load_state_dict({k: y.to(dtype) for k, y in own.items()}, strict=False)
            assert not missing and not unexpected, (missing[:8], unexpected[:8])
        for p in paths:
            px, grid, _ = pixels(p)
            with torch.no_grad():
                rows = j(t(px.to(dtype), torch.tensor([grid]))).float().numpy()
            np.save(f"{out}/{stem(p)}.features.{tag}.npy", rows)
            print(stem(p), tag, rows.shape, float(np.abs(rows).max()), flush=True)
sys.exit(bad)
