#!/usr/bin/env python3
"""The window merge of the release (its vit_merger, the release's weights) in f32 numpy on the engine's own input (NAME.stage7.bf16), set beside the
engine's output (NAME.stage8.bf16) and the same arithmetic with bf16 roundings where a bf16 reader rounds.
usage: merge_f32.py MODEL_DIR ROWS_DIR NAME"""
import json, struct, sys
import numpy as np
model, rows, name = sys.argv[1:4]
f = open(f"{model}/model.safetensors", "rb")
n = struct.unpack("<Q", f.read(8))[0]
hdr = json.loads(f.read(n))
def t(k):
    m = hdr[k]; a, b = m["data_offsets"]; f.seek(8 + n + a)
    raw = np.frombuffer(f.read(b - a), dtype=np.uint16).astype(np.uint32) << 16
    return raw.view(np.float32).reshape(m["shape"])
def bf(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).view(np.float32)
def load(p, c):
    raw = np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16
    return raw.view(np.float32).reshape(-1, c)
P = "model.vision_tower.vit_merger."
W = {k[len(P):]: t(k) for k in hdr if k.startswith(P)}
x = load(f"{rows}/{name}.stage7.bf16", 1152).astype(np.float64)
eng = load(f"{rows}/{name}.stage8.bf16", 1152)
def ln(v, w, b, eps=1e-6):
    m = v.mean(-1, keepdims=True); var = ((v - m) ** 2).mean(-1, keepdims=True)
    return (v - m) / np.sqrt(var + eps) * w + b
def run(rd):
    h = rd(ln(x, W["layer_norm1.weight"], W["layer_norm1.bias"]))
    q = rd(h @ W["self_attn.q_proj.weight"].T + W["self_attn.q_proj.bias"])
    k = rd(h @ W["self_attn.k_proj.weight"].T + W["self_attn.k_proj.bias"])
    v = rd(h @ W["self_attn.v_proj.weight"].T + W["self_attn.v_proj.bias"])
    nw, H, D = x.shape[0] // 4, 16, 72
    q = q.reshape(nw, 4, H, D); k = k.reshape(nw, 4, H, D); v = v.reshape(nw, 4, H, D)
    s = np.einsum("wihd,wjhd->whij", q, k) / np.sqrt(D)
    s = s - s.max(-1, keepdims=True); p = np.exp(s); tot = p.sum(-1, keepdims=True)
    o = rd(np.einsum("whij,wjhd->wihd", rd(p), v) / tot.transpose(0, 2, 1, 3).reshape(nw, 1, H, 1) if False else np.einsum("whij,wjhd->wihd", rd(p) / tot, v))
    o = o.reshape(-1, H * D)
    x1 = rd(x + rd(o @ W["self_attn.out_proj.weight"].T + W["self_attn.out_proj.bias"]))
    mean = rd(x1.reshape(nw, 4, 1152).mean(1))
    flat = x1.reshape(nw, 4 * 1152)
    u = rd(rd(ln(flat, W["pre_norm.weight"], W["pre_norm.bias"])) @ W["linear_1.weight"].T + W["linear_1.bias"])
    g = rd(0.5 * u * (1 + np.tanh(0.7978845608028654 * (u + 0.044715 * u ** 3))))
    return rd(mean + rd(g @ W["linear_2.weight"].T + W["linear_2.bias"]))
f32, b16 = run(lambda a: a), run(bf)
scale = np.abs(f32).max()
for nm, (a, b) in {"engine vs f32": (eng, f32), "engine vs bf16 points": (eng, b16), "bf16 points vs f32": (b16, f32)}.items():
    d = np.abs(a - b); i = np.unravel_index(d.argmax(), d.shape)
    print(f"{nm}: largest difference {d.max() / scale:.3e} of the largest magnitude {scale:.3f}, at row {i[0]} channel {i[1]} ({a[i]:.4f} against {b[i]:.4f})")
