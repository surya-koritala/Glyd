#!/usr/bin/env python3
"""Unlimited OCR, both releases, on the CPU beside the engine's.
  uocr_ref.py pixels DIR OUT IMAGE...    vLLM's processor's pixels for one image (its pure functions, Pillow) against NAME.patches.bf16
  uocr_ref.py rows DIR OUT IMAGE...      transformers' class's rows for the text in bf16 and in f32: NAME.features.{bf16,f32}.npy
  uocr_ref.py score DIR SAY.json OUT.json   the engine's own replies (say.py) read back in one pass, in f32 and in bf16: each token's place among the reference's
The text model of the second release: transformers' class of the first (UnlimitedOcr, the same layers), each attention vLLM's own pure functions of it
(dash_attention.py: page coordinates, rotary, router, blocks). VLLM_OCR = vLLM's deepseek_ocr.py, VLLM_DASH = its dash_attention.py: only their pure functions
are run. No code of the releases' repositories is run."""
import json, math, os, re, sys, types
import numpy as np, torch, transformers
import torch.nn.functional as F
from torch import nn
from PIL import Image, ImageOps
from safetensors import safe_open
torch.set_num_threads(int(os.environ.get("THREADS", "8")))
what, model = sys.argv[1], sys.argv[2].rstrip("/")
second = json.load(open(f"{model}/config.json"))["model_type"] == "unlimited-ocr"

def pure(path, start, end, extra=()):
    """The module's text between two of its definitions, run with torch alone about it."""
    text = open(path).read()
    env = {"torch": torch, "F": F, "nn": nn, "math": math, "Image": Image, "ImageOps": ImageOps, "envs": types.SimpleNamespace(VLLM_BATCH_INVARIANT=False), **dict(extra)}
    exec(compile(text[text.index(start):text.index(end)], path, "exec"), env)
    return env

ocr = pure(os.environ.get("VLLM_OCR", "vllm_deepseek_ocr.py"), "BASE_SIZE = 1024", "class ImageTransform:")
def views(image, count):
    """(the crops, the overview, the grid's columns and rows), each square's values [3, side, side], as vLLM's processors make them."""
    image = image.convert("RGB")
    cropping = second or count <= 1
    tiles, ratio = [], (1, 1)
    if (image.size[0] > 640 or image.size[1] > 640) and cropping:
        tiles, ratio = ocr["dynamic_preprocess"](image, image_size=640, max_num=16 if second else 32)
    if ratio == (1, 1):
        tiles = []
    whole = image if second or cropping else image.resize((640, 640))
    whole = ImageOps.pad(whole, (1024, 1024), color=(127, 127, 127))
    value = lambda x: (torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 255 - 0.5) / 0.5
    return [value(t) for t in tiles], value(whole), ratio
stem = lambda p: os.path.splitext(os.path.basename(p))[0]

def load(dtype):
    from transformers.models.unlimited_ocr.modeling_unlimited_ocr import UnlimitedOcrForConditionalGeneration as M
    d = model
    if second:
        d = f"{model}-as-first"
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(model):
            if f.endswith((".safetensors", ".index.json")) and not os.path.exists(f"{d}/{f}"):
                os.symlink(os.path.abspath(f"{model}/{f}"), f"{d}/{f}")
        c = json.load(open(f"{model}/config.json"))
        sp = c.pop("sparse_attention_config")
        c.pop("auto_map"), c.update(model_type="unlimited_ocr", architectures=["UnlimitedOcrForConditionalGeneration"], sliding_window=128)
        # (the wrapper's copy of the text's rotary settings, which the class has no place for; the attentions here turn by vLLM's page_rope)
        c.pop("rope_scaling", None), c.pop("rope_theta", None), c["language_config"].pop("auto_map", None)
        json.dump(c, open(f"{d}/config.json", "w"))
    m, info = M.from_pretrained(d, dtype=dtype, output_loading_info=True)
    left = sorted({re.sub(r"\d+", "N", k) for k in info["unexpected_keys"]})
    print(f"{tuple(m.dtype.__str__().split('.'))[-1]}: missing {sorted(info['missing_keys'])[:6]}, not read {left}", flush=True)
    assert not info["missing_keys"]
    if second:
        dash(m, sp, dtype)
    return m.eval()

def dash(m, sp, dtype):
    """Each attention of the second release in place of the first's: vLLM's dash_attention over the whole sequence, the prompt's length kept."""
    v = pure(os.environ.get("VLLM_DASH", "vllm_dash_attention.py"), "class RouterNorm", "TOKEN_ROLES_KEY")
    index = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
    eps = json.load(open(f"{model}/config.json"))["rms_norm_eps"]
    for i, layer in enumerate(m.model.language_model.layers):
        a = layer.self_attn
        own = f"model.layers.{i}.self_attn.dash_router."
        r = v["DashRouter"](a.q_proj.in_features, sp["sparse_index_dim"], eps)
        t = {}
        for k in [k for k in index if k.startswith(own)]:
            with safe_open(f"{model}/{index[k]}", "pt") as f:
                t[k.removeprefix(own)] = f.get_tensor(k)
        r.load_state_dict(t, strict=True)
        a.dash_router = r.to(dtype)
        def forward(hidden_states, a=a, i=i, **kw):
            x = hidden_states[0]
            q, k, val = (p(x).view(x.shape[0], -1, a.head_dim) for p in (a.q_proj, a.k_proj, a.v_proj))
            iq, ik = a.dash_router(x)
            out = v["dash_attention"](q, k, val, iq, ik, m.roles, a.dash_router.head_cls, sp, i, prompt_length=m.prompt)
            return a.o_proj(out.flatten(1))[None], None
        a.forward = forward

def features(m, sets, dtype):
    """The class's rows of each image: crops, then the overview, laid as lines (`get_image_features`)."""
    rows = []
    for tiles, whole, ratio in sets:
        r = m.model.get_image_features(whole[None].to(dtype), torch.stack(tiles).to(dtype) if tiles else None, [len(tiles)], [list(ratio)], return_dict=True)
        rows.append(r.pooler_output[0])
    return rows

@torch.no_grad()
def main():
    if what in ("pixels", "rows"):
        out, paths, bad = sys.argv[3], sys.argv[4:], 0
        if what == "pixels":
            for p in paths:
                tiles, whole, ratio = views(Image.open(p), 1)
                # (patches of 16 in row order, each its channels in turn; the crops, then the overview)
                want = torch.cat([F.unfold(x[None], 16, stride=16)[0].T.reshape(-1) for x in tiles + [whole]])
                raw = np.fromfile(f"{out}/{stem(p)}.patches.bf16", dtype=np.uint16)
                g = json.load(open(f"{out}/{stem(p)}.json"))
                if raw.size != want.numel():
                    print(f"{stem(p)}: FAIL: the processor's {want.numel()} values, crops {ratio}; the engine's {raw.size}, {g}")
                    bad += 1
                    continue
                ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16)
                same = int((ours == want.to(torch.bfloat16)).sum())
                bad += same != want.numel()
                im = Image.open(p)
                print(f"{stem(p)}: {im.mode} {im.size}, {len(tiles)} crops {tuple(ratio)}, {g['tokens']} tokens: {same} of {want.numel()} values the processor's rounded to bf16; "
                      f"largest difference from its f32 values {float((ours.float() - want).abs().max()):.6f}", flush=True)
        else:
            for dtype, tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
                m = load(dtype)
                for p in paths:
                    x = features(m, [views(Image.open(p), 1)], dtype)[0].float().numpy()
                    np.save(f"{out}/{stem(p)}.features.{tag}.npy", x)
                    print(stem(p), tag, x.shape, float(np.abs(x).max()), flush=True)
                del m
        return bad
    say, out, res = json.load(open(sys.argv[3])), sys.argv[4], {}
    image, page = 128815, 128827
    for dtype, tag in ((torch.float32, "f32"), (torch.bfloat16, "bf16")):
        m = load(dtype)
        for name, r in say.items():
            prompt, ids = r["prompt_ids"], r["ids"]
            seq = torch.tensor(prompt + ids[:-1])
            rows = features(m, [views(Image.open(p), len(r["paths"])) for p in r["paths"]], dtype)
            assert sum(x.shape[0] for x in rows) == prompt.count(image), (name, [x.shape[0] for x in rows], prompt.count(image))
            x = m.model.language_model.embed_tokens(seq)
            if rows:
                x[seq == image] = torch.cat(rows).to(x.dtype)
            n, s = len(prompt), len(seq)
            m.roles, m.prompt = (seq == image).long() + 2 * (seq == page).long(), n
            at = torch.arange(s)
            # (the first release: the prompt's tokens causal; a reply's token the whole prompt and the reply's last 128, itself the last)
            keep = (at[None] <= at[:, None]) & ((at[None] < n) | (at[None] > at[:, None] - 128))
            mask = torch.where(keep, 0.0, torch.finfo(dtype).min).to(dtype)[None, None]
            h = m.model.language_model(inputs_embeds=x[None], attention_mask={k: mask for k in ("full_attention", "reference_sliding_attention")}, use_cache=False).last_hidden_state
            lp = m.lm_head(h[0, n - 1:]).float().log_softmax(-1)
            top = lp.topk(20, -1)
            res.setdefault(name, {"n": n, "ids": ids})[tag] = [list(zip(i.tolist(), [round(a, 5) for a in v.tolist()])) for v, i in zip(top.values, top.indices)]
            json.dump(res, open(out, "w"))
        del m
    for name, r in res.items():
        steps, ids = say[name]["steps"], r["ids"]
        def far(a, b):
            d = []
            for x, y in zip(a, b):
                y = dict(map(tuple, y))
                d += [abs(v - y[t]) for t, v in list(map(tuple, x))[:5] if t in y]
            return f"mean {sum(d) / max(1, len(d)):.4f}, largest {max(d, default=0):.4f}"
        first = lambda s: [x[0][0] for x in s]
        same = sum(a == b for a, b in zip(ids, first(r["f32"])))
        both = sum(a == b for a, b in zip(first(r["bf16"]), first(r["f32"])))
        print(f"{name}: prompt {r['n']} tokens, reply {len(ids)}: {same} the f32 reference's choice (its bf16's: {both}); the five likeliest: the engine from f32 {far(r['f32'], steps)}; "
              f"the reference's bf16 from f32 {far(r['f32'], r['bf16'])}")
        for i, (a, b) in enumerate(zip(ids, first(r["f32"]))):
            if a != b:
                print(f"   token {i}: engine {steps[i][:2]}, f32 {r['f32'][i][:2]}, bf16 {r['bf16'][i][:2]}")
    return 0
sys.exit(main())
