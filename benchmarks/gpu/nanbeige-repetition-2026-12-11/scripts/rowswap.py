# Which rows carry it: transformers' float32 run from its own residual after layer K, but the rows named taken from Glyd's (GLYD_NB991_DUMP) or from
# transformers' bfloat16 run; then to the head; the last row's log-probabilities of the tokens asked. Also bf16 runs with the residual's rounding
# randomized (each layer's output rounded up or down at random, seeded): the spread a bf16 run's rounding alone gives.
# usage: python -I rowswap.py SNAPSHOT IDS_JSON DUMP REF_F32.pt REF_BF16.pt TOKENS K SEEDS [SHARE]   (DUMP -: the bf16 runs alone;
#   SHARE: one value in SHARE moved a step, 4 unsaid)
import json, struct, sys, torch
from safetensors import safe_open
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

snap, ids_path, dump = sys.argv[1], sys.argv[2], sys.argv[3]
toks, K, seeds = [int(t) for t in sys.argv[6].split(",")], int(sys.argv[7]), int(sys.argv[8])
share = int(sys.argv[9]) if len(sys.argv) > 9 else 4  # one value in SHARE moved
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda"
cfg = json.load(open(f"{snap}/config.json"))
lc = LlamaConfig(vocab_size=cfg["vocab_size"], hidden_size=cfg["hidden_size"], intermediate_size=cfg["intermediate_size"],
                 num_hidden_layers=cfg["num_hidden_layers"], num_attention_heads=cfg["num_attention_heads"],
                 num_key_value_heads=cfg["num_key_value_heads"], head_dim=cfg["head_dim"], rms_norm_eps=cfg["rms_norm_eps"],
                 max_position_embeddings=cfg["max_position_embeddings"], rope_theta=float(cfg["rope_theta"]), hidden_act="silu",
                 attention_bias=False, mlp_bias=False)
try:
    lc.rope_parameters = {"rope_type": "default", "rope_theta": float(cfg["rope_theta"])}
except Exception:
    pass
lc._attn_implementation = "eager"
idx = json.load(open(f"{snap}/model.safetensors.index.json"))["weight_map"]
files = {}
def W(name):
    f = idx[name]
    if f not in files:
        files[f] = safe_open(f"{snap}/{f}", framework="pt", device="cpu")
    return files[f].get_tensor(name)
L = cfg["num_hidden_layers"]
ids = json.load(open(ids_path)); T = len(ids)
sds = [{k[len(f"model.layers.{i}."):]: W(k) for k in idx if k.startswith(f"model.layers.{i}.")} for i in range(L)]
def build(dt):
    out = []
    for i in range(L):
        layer = LlamaDecoderLayer(lc, layer_idx=i)
        layer.load_state_dict(sds[i], strict=True)
        out.append(layer.to(dev, dt).eval())
    return out
norm_cpu, head_cpu, emb = W("model.norm.weight"), W("lm_head.weight"), W("model.embed_tokens.weight")
eps = cfg["rms_norm_eps"]
rot = LlamaRotaryEmbedding(lc).to(dev)
pos = torch.arange(T, device=dev)[None]
def run(layers, dt, x, start, jitter=None):
    nw, hd = norm_cpu.to(dev, dt), head_cpu.to(dev, dt)
    def norm(x):
        h = x.float()
        return nw * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(dt)
    cos, sin = rot(torch.zeros(1, dtype=dt, device=dev), pos)
    mask = torch.full((T, T), torch.finfo(dt).min, device=dev, dtype=dt).triu(1)[None, None]
    for at in range(start, 2 * L):
        o = layers[at % L](x, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
        x = o[0] if isinstance(o, tuple) else o
        if jitter is not None:
            # (the layer's output rounded the other way at random: one bf16 step up or down on one value in `share`)
            step = (x.float().abs() * 2.0 ** -8).to(dt)
            r = torch.randint(0, 2 * share, x.shape, generator=jitter, device=dev)
            x = torch.where(r == 0, x + step, torch.where(r == 1, x - step, x))
        if at == L - 1:
            x = norm(x)
    lp = torch.log_softmax((norm(x[0, -1:]) @ hd.T).float(), -1)[0].cpu()
    return "  ".join(f"{t} {float(lp[t]):.3f}" for t in toks)
raw = open(dump, "rb").read() if dump != "-" else b""
X, o = None, 0
while o < len(raw):
    l, n, r, w = struct.unpack_from("<4I", raw, o); o += 16
    if n == T and r == T and l == K:
        x = torch.frombuffer(bytearray(raw[o:o + 2 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
        d = torch.frombuffer(bytearray(raw[o + 2 * r * w:o + 4 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
        X = x if l == L - 1 else (x + d).to(torch.bfloat16).float()
    o += 4 * r * w
k_ref = K if K < L - 1 else (L if K == L - 1 else K + 1)
F = torch.load(sys.argv[4])["res"][k_ref] if dump != "-" else None
B = torch.load(sys.argv[5])["res"][k_ref] if dump != "-" else None
with torch.no_grad():
    l32 = build(torch.float32) if dump != "-" else None
    P = 1809
    sets = {"none": [], "all": list(range(T)), "prompt rows 0..1808": list(range(P)), "made rows 1809..1870": list(range(P, T)),
            "rows 1857..1870": list(range(1857, T)), "row 1242": [1242], "rows 1100..1400": list(range(1100, 1400)),
            "rows 0..899": list(range(900)), "rows 900..1808": list(range(900, P))}
    for name, rows in (sets.items() if dump != "-" else []):
        for src, S in (("glyd", X), ("bf16", B)):
            x = F.clone()
            x[rows] = S[rows]
            print(f"K={K} f32 with {src}'s {name}: {run(l32, torch.float32, x.to(dev)[None], K + 1)}", flush=True)
            if name == "none":
                break
    del l32
    torch.cuda.empty_cache()
    lb = build(torch.bfloat16)
    x0 = emb[torch.tensor(ids)].to(dev, torch.bfloat16)[None]
    print(f"bf16 plain: {run(lb, torch.bfloat16, x0, 0)}", flush=True)
    for s in range(seeds):
        g = torch.Generator(device=dev); g.manual_seed(s)
        print(f"bf16 rounding jitter 1/{share} seed {s}: {run(lb, torch.bfloat16, x0, 0, g)}", flush=True)
