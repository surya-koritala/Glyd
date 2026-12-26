"""Records the transformers fixtures the runtime's CPU reference kinds are checked against (glyd-engine/src/runtime/reference).

Each case builds one transformers module (an attention, a linear attention, ...) from a recent model's real config at reduced widths,
fills every parameter and the input with values both sides generate from the tensor's name (xorshift64 from its FNV-1a hash; see
reference/testing.rs), runs a causal prompt of a few tokens in float32 and writes the output. A fixture holds each tensor's name, shape
and range, never its values, so it stays a few KB.

    python glyd-engine/tests/runtime/record.py [CASE ...]

The block drafters' cases (dflash, dflash2, dspark) also need vLLM's source, its folder in VLLM_SRC: they run its own functions, read out of its files, not a copy.

Needs torch and transformers (the version is written into each fixture). Run with -I from a directory of its own.
"""

import json
import math
import os
import sys

import numpy as np
import torch
import transformers

HERE = os.path.dirname(os.path.abspath(__file__))
T = 7  # tokens of the prompt


def seed(name):
    h = 0xCBF29CE484222325
    for b in name.encode():
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h | 1


def fill(name, n, lo, hi):
    r = seed(name)
    out = np.empty(n, dtype=np.float32)
    lo32, span = np.float32(lo), np.float32(hi) - np.float32(lo)
    for i in range(n):
        r ^= (r << 13) & 0xFFFFFFFFFFFFFFFF
        r ^= r >> 7
        r ^= (r << 17) & 0xFFFFFFFFFFFFFFFF
        out[i] = lo32 + span * np.float32((r >> 40) / float(1 << 24))
    return out


assert seed("input") == 0x1EBBAE8F5810B65B


def ranges(name, shape):
    """A tensor's range by what it is: norm weights near 1 (or near 0 for (1+w) norms), products by their fan-in, the rest small."""
    leaf = name.split(".")[-1]
    if leaf in ("A_log",):
        return (-1.0, 0.5)
    if leaf in ("dt_bias",):
        return (-0.5, 0.5)
    if "norm" in name and len(shape) == 1:
        return (0.8, 1.2)
    if len(shape) >= 2:
        a = math.sqrt(3.0 / shape[-1])
        return (-a, a)
    return (-0.5, 0.5)


def fill_module(m, plus_one_norms=False, prefix=""):
    specs = {}
    with torch.no_grad():
        # (the routers' choice biases are buffers)
        params = list(m.named_parameters()) + [(n, b) for n, b in m.named_buffers() if n.endswith("e_score_correction_bias")]
        for name, p in params:
            name = prefix + name
            lo, hi = ranges(name, list(p.shape))
            if plus_one_norms and "norm" in name and p.dim() == 1:
                lo, hi = (-0.2, 0.2)
            v = fill(name, p.numel(), lo, hi)
            p.copy_(torch.from_numpy(v).view(p.shape))
            specs[name] = {"shape": list(p.shape), "lo": lo, "hi": hi}
    return specs


def causal(window=None):
    m = torch.full((T, T), float("-inf"))
    for i in range(T):
        for j in range(i + 1):
            if window is None or i - j < window:
                m[i, j] = 0.0
    return m.view(1, 1, T, T)


def inputs(hidden):
    x = torch.from_numpy(fill("input", T * hidden, -1.0, 1.0)).view(1, T, hidden)
    return x, torch.arange(T).view(1, T)


def write(case, what, source, hidden, specs, out, extra=None):
    j = {
        "what": what,
        "source": f"transformers {transformers.__version__}, torch {torch.__version__}: {source}",
        "tokens": T,
        "hidden": hidden,
        "positions": list(range(T)),
        "input": {"lo": -1.0, "hi": 1.0},
        "tensors": specs,
        "output": [float(v) for v in out.detach().reshape(-1).tolist()],
    }
    j.update(extra or {})
    with open(os.path.join(HERE, f"{case}.json"), "w") as f:
        json.dump(j, f, indent=1)
        f.write("\n")
    print(case, out.shape, f"{float(out.abs().max()):.3f}")


def qwen38_config():
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    # Qwen3.8-27B's layout (Qwen3_5ForConditionalGeneration): gated GQA with head dim 256 and partial rope 64/256 at theta 1e7, (1+w)
    # norms, Gated DeltaNet with 16 key and 48 value heads of 128 and a conv of 4; here at widths 64/32 and 2 key / 4 value heads of 16.
    c = Qwen3_5TextConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_hidden_layers=4, intermediate_size=128,
        vocab_size=256, rms_norm_eps=1e-6, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16,
        linear_value_head_dim=16, linear_conv_kernel_dim=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    )
    c._attn_implementation = "eager"
    return c


def qwen38_attention():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    c = qwen38_config()
    m = M.Qwen3_5Attention(c, 3).eval()
    specs = fill_module(m, plus_one_norms=True)
    x, pos = inputs(c.hidden_size)
    rot = M.Qwen3_5TextRotaryEmbedding(c)
    cos, sin = rot(x, pos.expand(3, 1, T))  # M-RoPE: a text position is the same on all three axes
    out, _ = m(x, (cos, sin), causal())
    write("qwen38_attention", "Qwen3.8 dense full-attention layer: gated GQA, (1+w) q/k norm, partial rope 0.25 at theta 1e7",
          "Qwen3_5Attention", c.hidden_size, specs, out)


def qwen38_gdn():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    c = qwen38_config()
    m = M.Qwen3_5GatedDeltaNet(c, 0).eval()
    specs = fill_module(m)
    x, _ = inputs(c.hidden_size)
    out = m(x)
    write("qwen38_gdn", "Qwen3.8 dense linear-attention layer: Gated DeltaNet, 2 key and 4 value heads, conv 4",
          "Qwen3_5GatedDeltaNet (torch chunked path, chunk 64)", c.hidden_size, specs, out)


def gemma4_config():
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    # gemma-4-12B's layout: sliding layers of head dim 256 (window 1,024, rope theta 1e4) and global layers of head dim 512 with one K=V head
    # and proportional rope 0.25 at theta 1e6, q/k norm with a weight, v norm without; scaling 1. Here head dims 16 and 32, window 4.
    c = Gemma4TextConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, global_head_dim=32, num_global_key_value_heads=1,
        attention_k_eq_v=True, num_hidden_layers=2, intermediate_size=128, vocab_size=256, rms_norm_eps=1e-6, sliding_window=4,
        layer_types=["sliding_attention", "full_attention"], num_kv_shared_layers=0, hidden_size_per_layer_input=0,
        rope_parameters={
            "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
            "full_attention": {"rope_type": "proportional", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.25},
        },
    )
    c._attn_implementation = "eager"
    return c


def gemma4_attention(layer, case, what):
    from transformers.models.gemma4 import modeling_gemma4 as M

    c = gemma4_config()
    m = M.Gemma4TextAttention(c, layer).eval()
    specs = fill_module(m)
    x, pos = inputs(c.hidden_size)
    lt = c.layer_types[layer]
    cos, sin = M.Gemma4TextRotaryEmbedding(c)(x, pos, lt)
    window = m.sliding_window
    out, _ = m(x, (cos, sin), causal(window), {})
    write(case, what, f"Gemma4TextAttention layer {layer} ({lt}, window {window})", c.hidden_size, specs, out, {"window": window})


def glm53flash_kda():
    from transformers.models.glm5_next import modeling_glm5_next as M
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

    # GLM-5.3-Flash's KDA layers: 64 heads of 128, conv 4, decay bounded below by -5 (as Kimi-K3's), low-rank gate and decay. Here 4 heads of 16.
    c = Glm5NextTextConfig(hidden_size=64, linear_num_heads=4, linear_head_dim=16, linear_conv_kernel_dim=4, linear_lower_bound=-5.0,
                           num_hidden_layers=2, layer_types=["linear_attention", "full_attention"], rms_norm_eps=1e-5)
    m = M.Glm5NextTextLinearAttention(c, 0).eval()
    specs = fill_module(m)
    x, _ = inputs(c.hidden_size)
    out = m(x)
    write("glm53flash_kda", "GLM-5.3-Flash linear-attention layer: Kimi delta attention, decay bound -5, 4 heads of 16",
          "Glm5NextTextLinearAttention (torch chunked path)", c.hidden_size, specs, out)


def glm53_mla():
    from transformers.models.glm_moe_dsa import modeling_glm_moe_dsa as M
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    # GLM-5.3's MLA (GlmMoeDsa): q_lora, kv_lora 512, nope 192 + rope 64 (interleaved), v 256; the DSA indexer keeps 2,048 tokens, so a
    # prompt shorter than that attends to every token. Here q_lora 32, kv_lora 16, nope 8 + rope 8, v 8, 4 heads.
    c = GlmMoeDsaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=8,
                        qk_rope_head_dim=8, v_head_dim=8, num_hidden_layers=1, index_topk=64, index_n_heads=2, index_head_dim=16,
                        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0}, rms_norm_eps=1e-6)
    c._attn_implementation = "eager"
    m = M.GlmMoeDsaAttention(c, 0).eval()
    specs = fill_module(m)
    x, pos = inputs(c.hidden_size)
    cos, sin = M.GlmMoeDsaRotaryEmbedding(c)(x, pos)
    out, _, _ = m(x, (cos, sin), causal(), position_ids=pos)
    write("glm53_mla", "GLM-5.3 latent attention: q_lora 32, kv_lora 16, nope 8 + interleaved rope 8, v 8, 4 heads",
          "GlmMoeDsaAttention (indexer top-k past the prompt)", c.hidden_size, specs, out)


def mlp_case(case, what, source, module, hidden, plus_one_norms=False):
    specs = fill_module(module, plus_one_norms)
    x, _ = inputs(hidden)
    write(case, what, source, hidden, specs, module(x))


def gemma4_mlp():
    from transformers.models.gemma4 import modeling_gemma4 as M

    c = gemma4_config()
    mlp_case("gemma4_mlp", "gemma-4-12B MLP: GELU-tanh gated, 64 -> 128", "Gemma4TextMLP", M.Gemma4TextMLP(c, 0).eval(), c.hidden_size)


def glm53_moe():
    from transformers.models.glm_moe_dsa import modeling_glm_moe_dsa as M
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    # GLM-5.3's MoE: sigmoid scores with a choice bias, top-8 of 256 in groups, renormed, x2.5, one shared expert. Here top-2 of 8 in 4
    # groups keeping 2 (so the group limit removes experts), inter 32.
    c = GlmMoeDsaConfig(hidden_size=64, n_routed_experts=8, num_experts_per_tok=2, n_group=4, topk_group=2, routed_scaling_factor=2.5,
                        norm_topk_prob=True, n_shared_experts=1, moe_intermediate_size=32, num_hidden_layers=1, hidden_act="silu")
    m = M.GlmMoeDsaMoE(c).eval()
    specs = fill_module(m)
    x, _ = inputs(c.hidden_size)
    write("glm53_moe", "GLM-5.3 MoE: sigmoid + choice bias, 4 groups keep 2, top-2 of 8, renorm x2.5, one shared expert",
          "GlmMoeDsaMoE", c.hidden_size, specs, m(x))


def dsv4_moe(layer, case):
    from transformers.models.deepseek_v4 import modeling_deepseek_v4 as M
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    # DeepSeek-V4's MoE: sqrt-softplus scores, a choice bias, hash routing (a token-id table) in the first layers, SwiGLU limit 10,
    # renormed, one shared expert. Here top-2 of 8, inter 32, a vocabulary of 32.
    c = DeepseekV4Config(hidden_size=64, num_local_experts=8, num_experts_per_tok=2, intermediate_size=32, vocab_size=32, num_hidden_layers=2,
                         mlp_layer_types=["hash_moe", "moe"], scoring_func="sqrtsoftplus", swiglu_limit=1.0, routed_scaling_factor=1.5)
    m = M.DeepseekV4SparseMoeBlock(c, layer).eval()
    specs = fill_module(m)
    hash_table = [[(t * 5 + j * 3) % 8 for j in range(2)] for t in range(32)]
    if m.is_hash:
        m.gate.tid2eid.copy_(torch.tensor(hash_table))
    ids = [(t * 11 + 3) % 32 for t in range(T)]
    x, _ = inputs(c.hidden_size)
    out = m(x, torch.tensor(ids).view(1, T))
    write(case, f"DeepSeek-V4 MoE layer ({c.mlp_layer_types[layer]}): sqrt-softplus, top-2 of 8, SwiGLU limit 1, x1.5, one shared expert",
          "DeepseekV4SparseMoeBlock", c.hidden_size, specs, out, {"token_ids": ids, "hash": hash_table if m.is_hash else None})


def qwen38_moe():
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    # Qwen3.8-2.4T-A95B's MoE (the Qwen3.5 MoE architecture): softmax top-k, renormed, a shared expert gated by sigmoid of its own
    # router. Here top-3 of 8, inter 32, shared 48.
    c = Qwen3_5MoeTextConfig(hidden_size=64, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=32, shared_expert_intermediate_size=48,
                             num_hidden_layers=1)
    mlp_case("qwen38_moe", "Qwen3.8 MoE: softmax top-3 of 8, renormed, sigmoid-gated shared expert", "Qwen3_5MoeSparseMoeBlock",
             M.Qwen3_5MoeSparseMoeBlock(c).eval(), c.hidden_size)


def rope_scaling():
    """Each rope_type's inverse frequencies and attention factor, from transformers' own ROPE_INIT_FUNCTIONS."""
    from transformers import LlamaConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    short = [round(1.0 + 0.05 * i, 4) for i in range(36)]
    long_ = [round(1.0 + 0.9 * i, 4) for i in range(36)]
    cases = [
        ("linear", 64, {"rope_type": "linear", "rope_theta": 10_000.0, "factor": 4.0}, None, 2048),
        ("dynamic", 64, {"rope_type": "dynamic", "rope_theta": 10_000.0, "factor": 2.0}, 4096, 2048),
        ("dynamic_short", 64, {"rope_type": "dynamic", "rope_theta": 10_000.0, "factor": 2.0}, 1000, 2048),
        # DeepSeek-V4's compressed layers: YaRN factor 16 over 65,536 positions on the 64 rotated of 512
        ("yarn", 64, {"rope_type": "yarn", "rope_theta": 10_000.0, "factor": 16.0, "original_max_position_embeddings": 65536, "beta_fast": 32, "beta_slow": 1}, None, 1048576),
        ("yarn_mscale", 64, {"rope_type": "yarn", "rope_theta": 10_000.0, "factor": 40.0, "original_max_position_embeddings": 4096, "beta_fast": 32, "beta_slow": 1,
                             "mscale": 1.0, "mscale_all_dim": 0.707}, None, 163840),
        ("llama3", 128, {"rope_type": "llama3", "rope_theta": 500_000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}, None, 131072),
        ("longrope_short", 96, {"rope_type": "longrope", "rope_theta": 10_000.0, "short_factor": short, "long_factor": long_, "original_max_position_embeddings": 4096, "partial_rotary_factor": 0.75}, 2048, 131072),
        ("longrope_long", 96, {"rope_type": "longrope", "rope_theta": 10_000.0, "short_factor": short, "long_factor": long_, "original_max_position_embeddings": 4096, "partial_rotary_factor": 0.75}, 8192, 131072),
    ]
    out = []
    for name, hd, rp, seq_len, max_pos in cases:
        c = LlamaConfig(hidden_size=hd * 4, num_attention_heads=4, head_dim=hd, max_position_embeddings=max_pos, rope_parameters=dict(rp))
        inv, af = ROPE_INIT_FUNCTIONS[rp["rope_type"]](c, None, seq_len=seq_len)
        out.append({"name": name, "head_dim": hd, "rope_parameters": rp, "seq_len": seq_len, "max_position_embeddings": max_pos,
                    "inv_freq": [float(v) for v in inv.tolist()], "attention_factor": float(af)})
        print(name, len(inv), float(af))
    with open(os.path.join(HERE, "rope_scaling.json"), "w") as f:
        json.dump({"what": "rope scaling variants", "source": f"transformers {transformers.__version__}: ROPE_INIT_FUNCTIONS", "cases": out}, f, indent=1)
        f.write("\n")


def glm53_mtp():
    """GLM-5.3's MTP head as tools/glm_ref.py's `mtp_forward` computes it (bf16 between steps), its latent attention and MoE being
    transformers' GLM-5.3 modules (checked on their own by glm53_mla and glm53_moe)."""
    import importlib.util

    from transformers.models.glm_moe_dsa import modeling_glm_moe_dsa as M
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    spec = importlib.util.spec_from_file_location("glm_ref", os.path.join(HERE, "..", "..", "tools", "glm_ref.py"))
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    c = GlmMoeDsaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=8,
                        qk_rope_head_dim=8, v_head_dim=8, num_hidden_layers=1, index_topk=64, index_n_heads=2, index_head_dim=16,
                        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0}, rms_norm_eps=1e-5, n_routed_experts=8,
                        num_experts_per_tok=2, n_group=4, topk_group=2, routed_scaling_factor=2.5, norm_topk_prob=True, n_shared_experts=1,
                        moe_intermediate_size=32, hidden_act="silu")
    c._attn_implementation = "eager"
    attn, moe = M.GlmMoeDsaAttention(c, 0).eval(), M.GlmMoeDsaMoE(c).eval()
    specs = fill_module(attn, prefix="attn.")
    specs.update(fill_module(moe, prefix="moe."))
    d, vocab = c.hidden_size, 32
    W = {}
    for name, shape, lo, hi in [("enorm", [d], 0.8, 1.2), ("hnorm", [d], 0.8, 1.2), ("eh_proj", [d, 2 * d], -math.sqrt(1.5 / d), math.sqrt(1.5 / d)),
                                ("norm_a", [d], 0.8, 1.2), ("norm_f", [d], 0.8, 1.2), ("head_norm", [d], 0.8, 1.2), ("embed", [vocab, d], -1.0, 1.0)]:
        W[name] = torch.from_numpy(fill(name, int(np.prod(shape)), lo, hi)).view(*shape)
        specs[name] = {"shape": shape, "lo": lo, "hi": hi}
    pos = torch.arange(T).view(1, T)
    cos, sin = M.GlmMoeDsaRotaryEmbedding(c)(torch.zeros(1, T, d), pos)
    g.mla_mixer = lambda h, W, cfg, stages=None, sel=None: g.bf(attn(g.f32(h).view(1, T, d), (cos, sin), causal(), position_ids=pos)[0].view(T, d))
    g.moe_mixer = lambda h, W, cfg, stages=None: g.bf(moe(g.f32(h).view(1, T, d)).view(T, d))
    toks = [(t * 7 + 2) % vocab for t in range(T)]
    prev = g.bf(torch.from_numpy(fill("input", T * d, -1.0, 1.0)).view(T, d))
    out = g.mtp_forward(prev, torch.tensor(toks), g.bf(W["embed"]), {k: g.bf(v) for k, v in W.items()}, {"eps": 1e-5})
    write("glm53_mtp", "GLM-5.3 MTP head: eh_proj of the normed embedding and hidden state, an MLA + MoE layer, the head norm",
          "tools/glm_ref.py mtp_forward with GlmMoeDsaAttention and GlmMoeDsaMoE inside", d, specs, g.f32(out), {"token_ids": toks})


def dsv4_mhc():
    """DeepSeek-V4's mHC residual around one sublayer, as DeepseekV4DecoderLayer applies it: the streams' weighted input through the
    norm and the sublayer (an MLP here: the residual rule does not depend on the body), then post x out + comb^T x streams."""
    from transformers.models.deepseek_v4 import modeling_deepseek_v4 as M
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    c = DeepseekV4Config(hidden_size=64, intermediate_size=32, swiglu_limit=10.0, hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6, rms_norm_eps=1e-6,
                         num_hidden_layers=1)
    hc, norm, mlp = M.DeepseekV4HyperConnection(c).eval(), M.DeepseekV4RMSNorm(64, eps=1e-6).eval(), M.DeepseekV4MLP(c).eval()
    specs = fill_module(hc, prefix="hc.")
    specs.update(fill_module(norm, prefix="norm."))
    specs.update(fill_module(mlp, prefix="mlp."))
    n, d = 4, 64
    x = torch.from_numpy(fill("input", T * n * d, -1.0, 1.0)).view(1, T, n, d)
    post, comb, collapsed = hc(x)
    out = post.unsqueeze(-1) * mlp(norm(collapsed)).unsqueeze(-2) + torch.matmul(comb.transpose(-1, -2), x)
    write("dsv4_mhc", "DeepSeek-V4 mHC around a sublayer: 4 streams of 64, 20 Sinkhorn iterations", "DeepseekV4HyperConnection, DeepseekV4RMSNorm, DeepseekV4MLP",
          n * d, specs, out.reshape(1, T, n * d))


VOCAB = 64


def fill_model(model, plus_one_norms=False):
    """Every parameter (and the persistent float buffers) of a whole model by its checkpoint name; stacked experts by each expert's
    released names (`experts.{e}.gate_proj.weight`, ...), as the description's weight map reads them."""
    specs = {}

    def gen(name, shape, lo=None, hi=None):
        if lo is None:
            lo, hi = ranges(name, shape)
            if plus_one_norms and "norm" in name and len(shape) == 1 and not name.endswith("linear_attn.norm.weight"):
                lo, hi = (-0.2, 0.2)
        if name.endswith("layer_scalar"):
            lo, hi = (0.5, 1.5)
        specs[name] = {"shape": list(shape), "lo": lo, "hi": hi}
        return torch.from_numpy(fill(name, int(np.prod(shape)), lo, hi)).view(*shape)

    with torch.no_grad():
        items = list(model.named_parameters()) + [(n, b) for n, b in model.named_buffers() if n.endswith("layer_scalar")]
        for name, p in items:
            if name.endswith("experts.gate_up_proj"):
                base = name[: -len("gate_up_proj")]
                e, two_i, h = p.shape
                for x in range(e):
                    p[x] = torch.cat([gen(f"{base}{x}.gate_proj.weight", [two_i // 2, h]), gen(f"{base}{x}.up_proj.weight", [two_i // 2, h])])
            elif name.endswith("experts.down_proj"):
                base = name[: -len("down_proj")]
                for x in range(p.shape[0]):
                    p[x] = gen(f"{base}{x}.down_proj.weight", list(p.shape[1:]))
            else:
                p.copy_(gen(name, list(p.shape)))
    return specs


def model_case(case, what, model, plus_one_norms=False):
    model.eval()
    specs = fill_model(model, plus_one_norms)
    toks = [(t * 13 + 5) % VOCAB for t in range(T)]
    logits = model(torch.tensor(toks).view(1, T)).logits
    write(case, what, type(model).__name__, VOCAB, specs, logits, {"config": json.loads(model.config.to_json_string()), "token_ids": toks})


def qwen38_model():
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    c = qwen38_config()
    c.vocab_size = VOCAB
    model_case("qwen38_model", "Qwen3.8 dense at reduced widths: 3 Gated DeltaNet layers and a gated attention layer", M.Qwen3_5ForCausalLM(c), True)


def qwen38_moe_model():
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig

    c = Qwen3_5MoeTextConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=32, num_hidden_layers=4, vocab_size=VOCAB,
                             rms_norm_eps=1e-6, linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
                             linear_conv_kernel_dim=4, num_experts=8, num_experts_per_tok=3, moe_intermediate_size=32, shared_expert_intermediate_size=48,
                             rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25},
                             layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    c._attn_implementation = "eager"
    model_case("qwen38_moe_model", "Qwen3.8 MoE at reduced widths: softmax top-3 of 8 with a gated shared expert in every layer",
               M.Qwen3_5MoeForCausalLM(c), True)


def gemma4_model():
    from transformers.models.gemma4 import modeling_gemma4 as M

    c = gemma4_config()
    c.vocab_size = VOCAB
    c.final_logit_softcapping = 30.0
    c.tie_word_embeddings = True
    model_case("gemma4_model", "gemma-4-12B at reduced widths: a sliding and a global layer, tied head, softcap 30", M.Gemma4ForCausalLM(c))


def llama_model():
    from transformers import LlamaConfig, LlamaForCausalLM

    c = LlamaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2, intermediate_size=128, vocab_size=VOCAB,
                    rms_norm_eps=1e-5, tie_word_embeddings=True, max_position_embeddings=131072,
                    rope_parameters={"rope_type": "llama3", "rope_theta": 500_000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                                     "original_max_position_embeddings": 8192})
    c._attn_implementation = "eager"
    model_case("llama_model", "Llama 3.2 layout at reduced widths: GQA, llama3 rope, tied head", LlamaForCausalLM(c))


def released_case(case, what, model, text_only=True):
    """A whole model in its checkpoint's own format: transformers writes the tiny model with `save_pretrained` (its reverse conversion
    gives the released tensor names), every tensor is regenerated from its released name, and `from_pretrained` loads them back through
    transformers' conversion. The fixture keeps the config.json transformers wrote and the released names."""
    import shutil
    import tempfile

    from safetensors import safe_open
    from safetensors.torch import save_file

    d = tempfile.mkdtemp()
    try:
        model.save_pretrained(d)
        specs, tensors = {}, {}
        files = [f for f in os.listdir(d) if f.endswith(".safetensors")]
        for fn in files:
            with safe_open(os.path.join(d, fn), "pt") as f:
                for name in f.keys():
                    shape = list(f.get_slice(name).get_shape())
                    if name.endswith("tid2eid"):
                        # hash routing's table: distinct experts per token, as integers
                        vocab_n, k = shape
                        experts = model.config.n_routed_experts
                        ints = [[(t * 5 + j * 3) % experts for j in range(k)] for t in range(vocab_n)]
                        tensors[name] = torch.tensor(ints, dtype=torch.int64)
                        specs[name] = {"shape": shape, "ints": [x for row in ints for x in row]}
                        continue
                    if text_only and ".visual." in name or name.startswith("model.visual."):
                        lo, hi = (-0.1, 0.1)
                    else:
                        lo, hi = ranges(name, shape)
                        if name.endswith("e_score_correction_bias"):
                            lo, hi = (-0.5, 0.5)
                    tensors[name] = torch.from_numpy(fill(name, int(np.prod(shape)), lo, hi)).view(*shape).contiguous()
                    if not name.startswith("model.visual."):
                        specs[name] = {"shape": shape, "lo": lo, "hi": hi}
            os.remove(os.path.join(d, fn))
        for f in os.listdir(d):
            if f.endswith(".index.json"):
                os.remove(os.path.join(d, f))
        save_file(tensors, os.path.join(d, "model.safetensors"), metadata={"format": "pt"})
        cfg = json.load(open(os.path.join(d, "config.json")))
        loaded = type(model).from_pretrained(d, dtype=torch.float32).eval()
        loaded.config._attn_implementation = "eager"
        for sub in ("text_config",):
            if hasattr(loaded.config, sub):
                getattr(loaded.config, sub)._attn_implementation = "eager"
        toks = [(t * 13 + 5) % VOCAB for t in range(T)]
        logits = loaded(input_ids=torch.tensor(toks).view(1, T)).logits
        write(case, what, type(model).__name__ + " (save_pretrained, from_pretrained)", VOCAB, specs, logits, {"config": cfg, "token_ids": toks})
    finally:
        shutil.rmtree(d)


def glm53_model():
    from transformers.models.glm_moe_dsa import modeling_glm_moe_dsa as M
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig

    # GLM-5.3's layout: MLA with the DSA indexer (top 2,048: every token of a short prompt), dense first layers then MoE (sigmoid +
    # choice bias, groups, renorm x2.5, a shared expert), interleaved rope on the shared key part.
    c = GlmMoeDsaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=8,
                        qk_rope_head_dim=8, v_head_dim=8, num_hidden_layers=3, first_k_dense_replace=1, mlp_layer_types=["dense", "sparse", "sparse"],
                        indexer_types=["full", "full", "full"], layer_types=["indexed_attention"] * 3, index_topk=64, index_n_heads=2, index_head_dim=16,
                        n_routed_experts=8, num_experts_per_tok=2, n_group=4, topk_group=2, routed_scaling_factor=2.5, n_shared_experts=1,
                        moe_intermediate_size=32, intermediate_size=128, vocab_size=VOCAB, pad_token_id=0, rms_norm_eps=1e-5,
                        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0})
    c._attn_implementation = "eager"
    released_case("glm53_model", "GLM-5.3 at reduced widths: MLA with the DSA indexer, a dense layer, two MoE layers", M.GlmMoeDsaForCausalLM(c))


def glm53flash_model():
    from transformers.models.glm5_next import modeling_glm5_next as M
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextConfig

    # GLM-5.3-Flash's layout: 3 KDA layers to one NoPE MLA (with the pooled-key indexer), 4 mHC streams with 20 Sinkhorn iterations and the
    # streams' mean at the end, a dense first layer then MoE with SwiGLU limit 10.
    tc = dict(hidden_size=64, num_attention_heads=4, num_key_value_heads=4, q_lora_rank=32, kv_lora_rank=16, qk_nope_head_dim=16, qk_rope_head_dim=0,
              v_head_dim=16, num_hidden_layers=4, layer_types=["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
              mlp_layer_types=["dense", "sparse", "sparse", "sparse"], indexer_types=["full"] * 4, linear_num_heads=4, linear_head_dim=16,
              intermediate_size=128, moe_intermediate_size=32, n_routed_experts=8, num_experts_per_tok=2, vocab_size=VOCAB, pad_token_id=0,
              index_topk=64, index_n_heads=2, index_head_dim=16, hc_mult=4, rms_norm_eps=1e-5)
    c = Glm5NextConfig(text_config=tc, vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64))
    c.text_config._attn_implementation = "eager"
    released_case("glm53flash_model", "GLM-5.3-Flash at reduced widths: KDA, NoPE MLA, MoE, 4 mHC streams", M.Glm5NextForConditionalGeneration(c))


def dsv4_model():
    from transformers.models.deepseek_v4 import modeling_deepseek_v4 as M
    from transformers.models.deepseek_v4.configuration_deepseek_v4 import DeepseekV4Config

    # DeepSeek-V4's layout at reduced widths, small enough that a 7-token prompt exercises every part: a window of 4, a CSA layer of
    # ratio 2 whose indexer keeps 2 entries, an HCA layer of ratio 4, hash routing in the first MoE layer, 4 mHC streams.
    c = DeepseekV4Config(hidden_size=64, num_attention_heads=4, head_dim=32, qk_rope_head_dim=8, partial_rotary_factor=0.25, q_lora_rank=32,
                         o_lora_rank=16, o_groups=2, num_hidden_layers=3,
                         layer_types=["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"],
                         mlp_layer_types=["hash_moe", "moe", "moe"], compress_rates={"compressed_sparse_attention": 2, "heavily_compressed_attention": 4},
                         sliding_window=4, index_n_heads=2, index_head_dim=16, index_topk=2, n_routed_experts=8, num_experts_per_tok=2,
                         moe_intermediate_size=32, vocab_size=VOCAB, pad_token_id=0, hc_mult=4, swiglu_limit=1.0, routed_scaling_factor=1.5,
                         rope_parameters={"main": {"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25},
                                          "compress": {"rope_type": "default", "rope_theta": 160_000.0, "partial_rotary_factor": 0.25}})
    c._attn_implementation = "eager"
    released_case("dsv4_model", "DeepSeek-V4 at reduced widths: window 4, CSA ratio 2 with a top-2 indexer, HCA ratio 4, hash MoE, 4 mHC streams",
                  M.DeepseekV4ForCausalLM(c))


def vllm_functions(path, names):
    """The functions `names` of vLLM's file `path` (under VLLM_SRC), compiled from its source alone: the package itself needs a GPU build to import."""
    import ast

    src = os.path.join(os.environ["VLLM_SRC"], path)
    tree = ast.parse(open(src).read())
    found = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in found) == sorted(names), f"{src}: {[n.name for n in found]}"
    for n in found:  # (the annotations name types that are not imported here)
        n.returns = None
        for a in n.args.args:
            a.annotation = None
    space = {"torch": torch, "F": torch.nn.functional, "_SLIDING_ATTENTION": "sliding_attention"}
    exec(compile(ast.Module(found, []), src, "exec"), space)
    return [space[n] for n in names]


def dflash(case, what, dflash_config, **keys):
    """A block drafter on a context of 9 positions, from the parts of transformers' Qwen3 layer in the order of vLLM's DFlash (DFlash2) decoder layer, with
    vLLM's own convolution, pair scores and rule for a layer's window and causality. With `markov_rank` a DSpark drafter: vLLM's qwen3_dspark.py adds to each row's
    logits the product of its two tables for the token chosen before it. With `attention_sink_bias` the attention is transformers' own with a logit a head
    beside its keys' (gpt-oss's)."""
    from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward as with_sinks
    from transformers.models.qwen3 import modeling_qwen3 as M
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    layer_attention, _ = vllm_functions("vllm/model_executor/models/qwen3_dflash.py", ["_resolve_layer_attention", "_dflash_layer_causal"])
    layer_attention.__globals__["Qwen3Config"] = Qwen3Config
    conv, score = vllm_functions("vllm/model_executor/models/qwen3_dflash2.py", ["_grouped_conv", "_score_edges_reference"])
    kind = "DFlash2DraftModel" if "selector_rank" in dflash_config else "Qwen3DSparkModel" if "markov_rank" in keys else "DFlashDraftModel"
    config = dict(architectures=[kind], model_type="qwen3", hidden_size=32,
                  intermediate_size=48, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-5, vocab_size=61,
                  hidden_act="silu", attention_bias=False, tie_word_embeddings=False, max_position_embeddings=4096,
                  rope_parameters={"rope_type": "default", "rope_theta": 500000.0}, num_target_layers=6, dflash_config=dflash_config, **keys)
    c = Qwen3Config(**{k: v for k, v in config.items() if k not in ("architectures", "model_type")})
    c._attn_implementation = "eager"
    d, block, ctx_len, targets, top = c.hidden_size, dflash_config["block_size"], 9, len(dflash_config["target_layer_ids"]), dflash_config.get("selector_top_k")
    specs = {}

    def tensor(name, *shape, lo=None, hi=None):
        a, b = ranges(name, list(shape)) if lo is None else (lo, hi)
        specs[name] = {"shape": list(shape), "lo": a, "hi": b}
        return torch.from_numpy(fill(name, math.prod(shape), a, b)).view(*shape)

    layers = [M.Qwen3DecoderLayer(c, i) for i in range(c.num_hidden_layers)]
    for i, l in enumerate(layers):
        specs.update(fill_module(l, prefix=f"layers.{i}."))
    rotary, eps = M.Qwen3RotaryEmbedding(c), c.rms_norm_eps

    def rms(name, x):
        n = M.Qwen3RMSNorm(d, eps)
        n.weight.copy_(tensor(name, d))
        return n(x)

    pos = torch.arange(ctx_len + block)
    states = torch.from_numpy(fill("context", ctx_len * targets * d, -1.0, 1.0)).view(ctx_len, targets * d)
    main = rms("hidden_norm.weight", states @ tensor("fc.weight", d, targets * d).T)
    embed, head = tensor("embed", c.vocab_size, d), tensor("head", c.vocab_size, d, lo=-1.0, hi=1.0)
    anchor = 7
    x = embed[torch.tensor([anchor] + [dflash_config["mask_token_id"]] * (block - 1))] * dflash_config.get("input_embedding_scale", 1.0)
    attentions = []
    if keys.get("attention_sink_bias"):
        for i, l in enumerate(layers):
            l.self_attn.sinks = tensor(f"layers.{i}.self_attn.attention_sink_bias", c.num_attention_heads, lo=-1.0, hi=2.0)

    def attend(l, i, h):
        window, causal = layer_attention(c, i)
        attentions.append([window, causal])
        a, both = l.self_attn, torch.cat([main, h])[None]
        shape = lambda y: y.view(1, y.shape[1], -1, c.head_dim)
        q, k, v = a.q_norm(shape(a.q_proj(h[None]))).transpose(1, 2), a.k_norm(shape(a.k_proj(both))).transpose(1, 2), shape(a.v_proj(both)).transpose(1, 2)
        cos, sin = rotary(both, pos[None])
        k = M.apply_rotary_pos_emb(k, k, cos, sin)[0]
        q = M.apply_rotary_pos_emb(q, q, cos[:, ctx_len:], sin[:, ctx_len:])[0]
        back = pos[ctx_len:, None] - pos[None, :]
        seen = (back < window if window else torch.ones_like(back, dtype=torch.bool)) & (back >= 0 if causal else torch.ones_like(back, dtype=torch.bool))
        mask = torch.where(seen, 0.0, float("-inf"))[None, None]
        o, _ = (with_sinks if hasattr(a, "sinks") else M.eager_attention_forward)(a, q, k, v, mask, scaling=a.scaling, dropout=0.0)
        return a.o_proj(o.reshape(1, block, -1))[0]

    def between(name, h, body):
        taps, group = dflash_config.get("conv_kernel_size"), dflash_config.get("conv_group_size")
        if not taps:
            return body(h)
        w = (h @ tensor(f"{name}.kernel_projection.weight", 2 * taps * d // group, d).T).view(block, 2, taps, d // group)
        base = tensor(f"{name}.base_kernel", 2, taps, d, lo=-0.5, hi=1.0)
        side = lambda y, s: conv(y, w[:, s], base[s], block, d // group, group, taps)
        return side(body(side(h, 0)), 1)

    for i, l in enumerate(layers):
        x = x + between(f"layers.{i}.attention_conv", l.input_layernorm(x), lambda h: attend(l, i, h))
        x = x + between(f"layers.{i}.mlp_conv", l.post_attention_layernorm(x), l.mlp)
    first = 0 if dflash_config.get("sample_from_anchor") else 1
    h = rms("norm.weight", x)[first:]
    logits = h @ head.T * dflash_config.get("output_multiplier", 1.0)
    if cap := dflash_config.get("final_logit_softcapping"):
        logits = cap * torch.tanh(logits / cap)
    extra = {"config": config, "layer_attentions": attentions, "context": ctx_len, "anchor": anchor}
    if top:
        rank = dflash_config["selector_rank"]
        unary, cand = logits.topk(top)
        p, s = (tensor(f"candidate_selector.{n}_codebook", c.vocab_size, rank, lo=-1.0, hi=1.0) for n in ("predecessor", "successor"))
        proj = h @ tensor("candidate_selector.hidden_projection.weight", rank, d).T
        edges = score(p, s, cand[None], unary[None], proj[None], torch.tensor([anchor]), top)[0]
        at, tokens = 0, []
        for j in range(len(h)):
            at = int(edges[j, at].argmax())
            tokens.append(int(cand[j, at]))
        extra |= {"candidates": cand.tolist(), "scores": [float(v) for v in edges.reshape(-1)]}
    elif rank := keys.get("markov_rank"):
        p, s = (tensor(f"markov_head.markov_w{n}.weight", c.vocab_size, rank, lo=-1.0, hi=1.0) for n in (1, 2))
        tokens, scores = [anchor], []
        for row in logits:
            scores.append(row + s @ p[tokens[-1]])
            tokens.append(int(scores[-1].argmax()))
        tokens = tokens[1:]
        extra |= {"scores": [float(v) for v in torch.stack(scores).reshape(-1)]}
    else:
        tokens = logits.argmax(-1).tolist()
    write(case, what, "Qwen3's layers with vLLM's qwen3_dflash.py and " + ("qwen3_dspark.py" if "markov_rank" in keys else "qwen3_dflash2.py"), d, specs, logits, extra | {"tokens_drafted": tokens})


def muse_glimmer_assistant():
    """A block drafter by the class its release is made for (transformers' MuseGlimmerAssistantModel), its cache driven as its candidate generator drives it: a first
    block on a context longer than the window, then a second one after 3 more positions, whose logits are the ones written."""
    from transformers.cache_utils import DFlashCache
    from transformers.models.muse_glimmer_assistant import modeling_muse_glimmer_assistant as M
    from transformers.models.muse_glimmer_assistant.configuration_muse_glimmer_assistant import MuseGlimmerAssistantConfig

    config = dict(architectures=["MuseGlimmerAssistantModel"], model_type="muse_glimmer_assistant", hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-5, hidden_act="silu", max_position_embeddings=4096,
                  rope_parameters={"rope_type": "default", "rope_theta": 500000.0}, sliding_window=8, layer_types=["sliding_attention"] * 2, block_size=6,
                  mask_token_id=60, target_layer_ids=[0, 2, 5])
    c = MuseGlimmerAssistantConfig(**{k: v for k, v in config.items() if k not in ("architectures", "model_type")})
    c._attn_implementation = "eager"
    m = M.MuseGlimmerAssistantModel(c).float().eval()
    specs = fill_module(m)
    d, block, vocab, first, ctx_len, targets, anchor = c.hidden_size, c.block_size, 61, 12, 15, len(c.target_layer_ids), 7

    def tensor(name, *shape, lo=None, hi=None):
        a, b = ranges(name, list(shape)) if lo is None else (lo, hi)
        specs[name] = {"shape": list(shape), "lo": a, "hi": b}
        return torch.from_numpy(fill(name, math.prod(shape), a, b)).view(*shape)

    embed, head = tensor("embed", vocab, d), tensor("head", vocab, d, lo=-1.0, hi=1.0)
    states = torch.from_numpy(fill("context", ctx_len * targets * d, -1.0, 1.0)).view(1, ctx_len, targets * d)
    cache = DFlashCache(config=c)
    cache.activate_past_recording()

    def run(at, to, last):
        cache.set_previous_accepted_tokens(to - at)
        x = embed[torch.tensor([last] + [c.mask_token_id] * (block - 1))][None]
        h = m(noise_embeds=x, context_hidden_states=states[:, at:to], position_ids=torch.arange(at, to + block)[None], attention_mask=torch.ones(1, to + block), past_key_values=cache)
        return (h.last_hidden_state[0, 1:] @ head.T)

    alone = run(0, first, 5)
    cache.crop(-block)
    logits = run(first, ctx_len, anchor)
    write("muse_glimmer_assistant", "a DFlash drafter by its release's own class at reduced widths: a block of 6, a window of 8 on either side, 15 positions of context in two passes",
          "transformers' modeling_muse_glimmer_assistant.py", d, specs, logits,
          {"config": config, "context": ctx_len, "anchor": anchor, "tokens_drafted": logits.argmax(-1).tolist(), "first_context": first, "first_anchor": 5,
           "first_output": [float(v) for v in alone.reshape(-1)]})


def dflash_layers():
    """Each layer's window and causality as vLLM's rule reads them from the forms the releases' configs have: no tensors, the configs and the answers."""
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    layer_attention, _ = vllm_functions("vllm/model_executor/models/qwen3_dflash.py", ["_resolve_layer_attention", "_dflash_layer_causal"])
    full, slide = "full_attention", "sliding_attention"
    forms = [
        (dict(is_causal=False, sliding_window=32, use_sliding_window=True, max_window_layers=3, layer_types=[slide] * 3), {}),
        (dict(), dict(use_swa=True, swa_window_size=64)),
        (dict(sliding_window=32, use_sliding_window=True, layer_types=[slide, slide, full]), {}),
        (dict(layer_types=[full] * 3), {}),
        (dict(sliding_window=32, use_sliding_window=True, max_window_layers=1), {}),
        (dict(layer_types=[full] * 3), dict(causal=True)),
        (dict(is_causal=True, sliding_window=32, use_sliding_window=True, layer_types=[slide, full, full]), dict(causal=False)),
        (dict(sliding_window=32, use_sliding_window=True, layer_types=[full, slide, full]), dict(use_swa=True, swa_window_size=16)),
    ]
    out = []
    for keys, nested in forms:
        c = Qwen3Config(num_hidden_layers=3, dflash_config=nested, **keys)
        out.append({"config": keys, "dflash_config": nested, "layers": [list(layer_attention(c, i)) for i in range(3)]})
        print(out[-1])
    with open(os.path.join(HERE, "dflash_layers.json"), "w") as f:
        json.dump({"what": "a DFlash drafter's layers: [window, causal] by vLLM's _resolve_layer_attention", "forms": out}, f, indent=1)
        f.write("\n")


CASES = {
    "dflash_layers": dflash_layers,
    "muse_glimmer_assistant": muse_glimmer_assistant,
    "dflash2": lambda: dflash(
        "dflash2", "a DFlash2 drafter at reduced widths: a block of 6 filled in, no layer causal, a window of 8, convolutions of 2 taps, 5 candidates of rank 4",
        dict(block_size=6, mask_token_id=60, target_layer_ids=[0, 2, 5], conv_kernel_size=2, conv_group_size=8, selector_rank=4, selector_top_k=5),
        is_causal=False, sliding_window=8, use_sliding_window=True, max_window_layers=2, layer_types=["sliding_attention"] * 2),
    "dflash": lambda: dflash(
        "dflash", "a DFlash drafter at reduced widths: a block of 4 whose every row guesses the next token, a causal layer with a window of 6 and a full one, scales",
        dict(block_size=4, mask_token_id=60, target_layer_ids=[3], sample_from_anchor=True, input_embedding_scale=2.0, output_multiplier=0.5,
             final_logit_softcapping=3.0),
        sliding_window=6, use_sliding_window=True, max_window_layers=0, layer_types=["sliding_attention", "full_attention"]),
    "dspark": lambda: dflash(
        "dspark", "a DSpark drafter at reduced widths: a block of 6 filled in, every layer causal with a window of 8, a sink a head, a Markov head of rank 4",
        dict(block_size=6, mask_token_id=60, target_layer_ids=[0, 2, 5], sample_from_anchor=False, causal=True, use_swa=True, swa_window_size=8),
        sliding_window=8, layer_types=["sliding_attention"] * 2, attention_sink_bias=True, markov_rank=4, markov_head_type="vanilla"),
    "dsv4_model": dsv4_model,
    "glm53_model": glm53_model,
    "glm53flash_model": glm53flash_model,
    "qwen38_model": qwen38_model,
    "qwen38_moe_model": qwen38_moe_model,
    "gemma4_model": gemma4_model,
    "llama_model": llama_model,
    "dsv4_mhc": dsv4_mhc,
    "glm53_mtp": glm53_mtp,
    "rope_scaling": rope_scaling,
    "gemma4_mlp": gemma4_mlp,
    "glm53_moe": glm53_moe,
    "dsv4_hash_moe": lambda: dsv4_moe(0, "dsv4_hash_moe"),
    "dsv4_moe": lambda: dsv4_moe(1, "dsv4_moe"),
    "qwen38_moe": qwen38_moe,
    "qwen38_attention": qwen38_attention,
    "qwen38_gdn": qwen38_gdn,
    "gemma4_sliding": lambda: gemma4_attention(0, "gemma4_sliding", "gemma-4-12B sliding layer: GQA, head dim 16, window 4, rope theta 1e4, q/k/v norm"),
    "gemma4_global": lambda: gemma4_attention(1, "gemma4_global", "gemma-4-12B global layer: one K=V head of 32, proportional rope 0.25 at theta 1e6"),
    "glm53flash_kda": glm53flash_kda,
    "glm53_mla": glm53_mla,
}

if __name__ == "__main__":
    torch.manual_seed(0)
    for name in sys.argv[1:] or list(CASES):
        with torch.no_grad():
            CASES[name]()
