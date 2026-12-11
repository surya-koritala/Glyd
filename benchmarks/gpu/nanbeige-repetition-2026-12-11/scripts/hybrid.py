# Where Glyd's lead for the repeated token comes from: transformers' float32 run (ref.py's model) started from another run's residual after layer k
# (as the layers run: 0..21 the first pass, 21 its final norm, 22..43 the second), every row, and run to the head; the last row's log-probabilities
# of the tokens asked, for each k. The other run: Glyd's (its GLYD_NB991_DUMP of every row) or transformers' bfloat16 run (ref.py ... bfloat16 T).
# usage: python -I hybrid.py SNAPSHOT IDS_JSON SOURCE glyd:DUMP|pt:REF.pt TOKENS(a,b,c) K,K,...
import json, struct, sys, torch
from safetensors import safe_open
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

snap, ids_path, source, toks, ks = sys.argv[1], sys.argv[2], sys.argv[3], [int(t) for t in sys.argv[4].split(",")], [int(k) for k in sys.argv[5].split(",")]
torch.backends.cuda.matmul.allow_tf32 = False
dtype, dev = torch.float32, "cuda"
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
layers = []
for i in range(L):
    layer = LlamaDecoderLayer(lc, layer_idx=i)
    layer.load_state_dict({k[len(f"model.layers.{i}."):]: W(k) for k in idx if k.startswith(f"model.layers.{i}.")}, strict=True)
    layers.append(layer.to(dev, dtype).eval())
norm_w = W("model.norm.weight").to(dev, dtype)
eps = cfg["rms_norm_eps"]
def norm(x):
    h = x.float()
    return norm_w * (h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)).to(dtype)
head = W("lm_head.weight").to(dev, dtype)
ids = json.load(open(ids_path))
T = len(ids)
rot = LlamaRotaryEmbedding(lc).to(dev)
pos = torch.arange(T, device=dev)[None]

# the other run's residual after layer k as run (all rows)
if source.startswith("glyd:"):
    raw = open(source[5:], "rb").read()
    recs, o = {}, 0
    while o < len(raw):
        l, n, r, w = struct.unpack_from("<4I", raw, o); o += 16
        if n == T and r == T:
            x = torch.frombuffer(bytearray(raw[o:o + 2 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
            d = torch.frombuffer(bytearray(raw[o + 2 * r * w:o + 4 * r * w]), dtype=torch.int16).view(torch.bfloat16).float().view(r, w)
            recs[l] = x if l == L - 1 else (x + d).to(torch.bfloat16).float()
        o += 4 * r * w
    def other(k):
        return recs[k]
else:
    res = torch.load(source[3:])["res"]
    assert res.shape[1] == T
    def other(k):
        return res[k if k < L - 1 else (L if k == L - 1 else k + 1)]
with torch.no_grad():
    cos, sin = rot(torch.zeros(1, dtype=dtype, device=dev), pos)
    mask = torch.full((T, T), torch.finfo(dtype).min, device=dev, dtype=dtype).triu(1)[None, None]
    for k in ks:
        x = other(k).to(dev, dtype)[None]
        # the layers after k as they run: (pass, layer) pairs, the norm after pass 0's last
        order = [(p, i) for p in range(2) for i in range(L)]
        for at in range(k + 1, 2 * L):
            p, i = order[at]
            if at == L:  # pass 1 starts: pass 0's norm was applied unless k is pass 0's last layer, whose residual Glyd gives normed already
                pass
            o = layers[i](x, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
            x = o[0] if isinstance(o, tuple) else o
            if at == L - 1:
                x = norm(x)
        if k < L - 1:
            pass
        lp = torch.log_softmax((norm(x[0, -1:]) @ head.T).float(), -1)[0].cpu()
        print(f"k={k:2d} " + "  ".join(f"{t} {float(lp[t]):.3f}" for t in toks), flush=True)
