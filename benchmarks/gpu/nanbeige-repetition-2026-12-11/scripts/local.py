# Each of Glyd's layers on its own input: the layer's attention and MLP in transformers' float32 and bfloat16 given Glyd's residual before the layer
# (every row), against Glyd's own: the attention's output (X - input) and the MLP's (D, on Glyd's X), each row's relative L2 distance from float32.
# usage: python -I local.py SNAPSHOT IDS_JSON DUMP [LAYERS]
import json, struct, sys, torch
from safetensors import safe_open
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

snap, ids_path, dump = sys.argv[1], sys.argv[2], sys.argv[3]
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
ids = json.load(open(ids_path))
T = len(ids)
raw = open(dump, "rb").read()
X, D, o = {}, {}, 0
while o < len(raw):
    l, n, r, w = struct.unpack_from("<4I", raw, o); o += 16
    if n == T and r == T:
        X[l] = torch.frombuffer(bytearray(raw[o:o + 2 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
        D[l] = torch.frombuffer(bytearray(raw[o + 2 * r * w:o + 4 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
    o += 4 * r * w
emb = W("model.embed_tokens.weight")[torch.tensor(ids)].float()
def resid(l):  # Glyd's residual after layer l as run (l = 21: normed); l = -1: the embedding
    if l < 0: return emb
    return X[l] if l == L - 1 else (X[l] + D[l]).to(torch.bfloat16).float()
sel = [int(v) for v in sys.argv[4].split(",")] if len(sys.argv) > 4 else list(range(2 * L))
rot = LlamaRotaryEmbedding(lc).to(dev)
pos = torch.arange(T, device=dev)[None]
def rel(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-30)).cpu()
print("layer: attention output | MLP output; each: Glyd's median, max@row, bf16's median, max@row; rows where Glyd's > 3x bf16's and > 0.02")
with torch.no_grad():
    for l in sel:
        if l == L - 1:
            continue  # Glyd's X after this layer is normed in place: its attention's output is not kept
        i = l % L
        sd = {k[len(f"model.layers.{i}."):]: W(k) for k in idx if k.startswith(f"model.layers.{i}.")}
        outs = {}
        for dt in (torch.float32, torch.bfloat16):
            layer = LlamaDecoderLayer(lc, layer_idx=i)
            layer.load_state_dict(sd, strict=True)
            layer = layer.to(dev, dt).eval()
            cos, sin = rot(torch.zeros(1, dtype=dt, device=dev), pos)
            mask = torch.full((T, T), torch.finfo(dt).min, device=dev, dtype=dt).triu(1)[None, None]
            x = resid(l - 1).to(dev, dt)[None]
            a = layer.self_attn(hidden_states=layer.input_layernorm(x), position_embeddings=(cos, sin), attention_mask=mask)[0]
            m = layer.mlp(layer.post_attention_layernorm(X[l].to(dev, dt)[None]))
            outs[dt] = (a[0].float(), m[0].float())
            del layer
        ga = X[l].to(dev) - resid(l - 1).to(dev)
        gm = D[l].to(dev)
        ea, ba = rel(ga, outs[torch.float32][0]), rel(outs[torch.bfloat16][0], outs[torch.float32][0])
        # (Glyd's attention output is X - input, which has X's rounding in it: bf16's measured the same way)
        bxa = rel((resid(l - 1).to(dev) + outs[torch.bfloat16][0]).to(torch.bfloat16).float() - resid(l - 1).to(dev), outs[torch.float32][0])
        em, bm = rel(gm, outs[torch.float32][1]), rel(outs[torch.bfloat16][1], outs[torch.float32][1])
        bad_a = ((ea > 3 * bxa) & (ea > 0.02)).nonzero().flatten().tolist()
        bad_m = ((em > 3 * bm) & (em > 0.02)).nonzero().flatten().tolist()
        f = lambda e: f"{e.median():.4f} {e.max():.4f}@{int(e.argmax())}"
        print(f"p{l // L}.{i:<2} attn glyd {f(ea)} bf16 {f(bxa)} apart {len(bad_a)} {bad_a[:8]} | mlp glyd {f(em)} bf16 {f(bm)} apart {len(bad_m)} {bad_m[:8]}", flush=True)
