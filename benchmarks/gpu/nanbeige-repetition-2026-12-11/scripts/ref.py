# Nanbeige 4.2's forward pass on transformers' own Llama layers (LlamaDecoderLayer, LlamaRotaryEmbedding, eager attention), looped as the release's
# modeling code loops them (num_loops passes over the 22 layers, the model's final norm after every pass, a pass's own keys and values), in float32
# or bfloat16, on a prompt of token ids: the last rows' log-probabilities, and the residual after every layer of every pass at the last rows.
# No file of the repository but its weights and config is read; none of its code is run.
# usage: python -I ref.py SNAPSHOT IDS_JSON OUT.pt [float32|bfloat16] [LAST_ROWS]
import json, sys, torch
from safetensors import safe_open
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

snap, ids_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[sys.argv[4] if len(sys.argv) > 4 else "float32"]
last = int(sys.argv[5]) if len(sys.argv) > 5 else 1
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
cfg = json.load(open(f"{snap}/config.json"))
assert cfg["model_type"] == "nanbeige" and not cfg.get("attention_bias") and not cfg.get("skip_loop_final_norm")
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
dev = "cuda"
L, P = cfg["num_hidden_layers"], cfg["num_loops"]
layers = []
for i in range(L):
    layer = LlamaDecoderLayer(lc, layer_idx=i)
    sd = {k[len(f"model.layers.{i}."):]: W(k) for k in idx if k.startswith(f"model.layers.{i}.")}
    missing, unexpected = layer.load_state_dict(sd, strict=True), None
    layers.append(layer.to(dev, dtype).eval())
norm_w = W("model.norm.weight").to(dev, dtype)
eps = cfg["rms_norm_eps"]
def norm(x):
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return norm_w * h.to(dtype)
emb = W("model.embed_tokens.weight")
head = W("lm_head.weight").to(dev, dtype)
ids = json.load(open(ids_path))
T = len(ids)
rot = LlamaRotaryEmbedding(lc).to(dev)
pos = torch.arange(T, device=dev)[None]
with torch.no_grad():
    x = emb[torch.tensor(ids)].to(dev, dtype)[None]
    cos, sin = rot(x, pos)
    mask = torch.full((T, T), torch.finfo(dtype).min, device=dev, dtype=dtype).triu(1)[None, None]
    res = []
    for p in range(P):
        for i in range(L):
            o = layers[i](x, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
            x = o[0] if isinstance(o, tuple) else o
            res.append(x[0, -last:].float().cpu())
        x = norm(x)
        res.append(x[0, -last:].float().cpu())
    logits = (x[0, -last:] @ head.T).float()
    lp = torch.log_softmax(logits, -1).cpu()
torch.save({"ids": ids, "dtype": str(dtype), "res": torch.stack(res), "lp": lp}, out)
for r in range(last):
    v, k = lp[r].topk(5)
    print(f"row {T - last + r}: " + "  ".join(f"{int(a)} {float(b):.3f}" for a, b in zip(k, v)))
