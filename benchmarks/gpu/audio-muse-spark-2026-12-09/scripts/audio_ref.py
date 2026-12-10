# The release's audio tower assembled from transformers 5.18.0's own modules (it has no class of the tower: Muse Spark's audio model came after it), as
# MuseSparkAudioModel builds it (transformers' main branch, modular_muse_spark.py): each stage folds `patch` rows, a Linear and an RMS norm (Muse Glimmer's),
# then its blocks: a causal depthwise convolution (VoxtralRealtimeCausalConv1d), the norm and CLIP's MLP, added; then the norm, the projection and its
# norm. Run on the CPU in bf16 and in f32 on each clip's samples as the engine read them (towercheck --out D: NAME.samples.bf16), beside the engine's rows.
import json, sys, numpy as np, torch
from safetensors import safe_open
from transformers.activations import ACT2FN
from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerRMSNorm as RMS
from transformers.models.voxtral_realtime.modeling_voxtral_realtime import VoxtralRealtimeCausalConv1d as Conv

d, eo, names = sys.argv[1], sys.argv[2], sys.argv[3:]
ac = json.load(open(f"{d}/config.json"))["audio_config"]
w = {}
with safe_open(f"{d}/audio.safetensors", "pt") as f:
    for k in f.keys():
        w[k[len("model.audio_tower."):]] = f.get_tensor(k)
class Block(torch.nn.Module):
    def __init__(self, h, k, ratio, eps, act):
        super().__init__()
        self.conv = Conv(h, h, kernel_size=k, cache_key="x", groups=h, bias=True)
        self.norm = RMS(h, eps=eps)
        self.fc1, self.fc2, self.act = torch.nn.Linear(h, int(h * ratio)), torch.nn.Linear(int(h * ratio), h), ACT2FN[act]
    def forward(self, x):
        y = self.conv(x.transpose(1, 2)).transpose(1, 2)
        return x + self.fc2(self.act(self.fc1(self.norm(y))))
class Stage(torch.nn.Module):
    def __init__(self, i, before):
        super().__init__()
        h, p = ac["hidden_sizes"][i], ac["patch_sizes"][i]
        self.p = p
        self.proj, self.norm = torch.nn.Linear(before * p, h), RMS(h, eps=ac["rms_norm_eps"])
        self.blocks = torch.nn.ModuleList(Block(h, ac["conv_kernel_size"], ac["mlp_ratio"], ac["rms_norm_eps"], ac["hidden_act"]) for _ in range(ac["depths"][i]))
    def forward(self, x):
        b, t, c = x.shape
        x = self.norm(self.proj(x.reshape(b, t // self.p, self.p * c)))
        for blk in self.blocks:
            x = blk(x)
        return x
class Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        before, stages = 1, []
        for i in range(ac["num_hidden_layers"]):
            stages.append(Stage(i, before))
            before = ac["hidden_sizes"][i]
        self.stages = torch.nn.ModuleList(stages)
        self.norm, self.proj, self.post = RMS(before, eps=ac["rms_norm_eps"]), torch.nn.Linear(before, ac["out_hidden_size"]), RMS(ac["out_hidden_size"], eps=ac["rms_norm_eps"])
    def forward(self, wave):
        x = wave.unsqueeze(-1)
        for s in self.stages:
            x = s(x)
        return self.post(self.proj(self.norm(x)))
def load(dtype):
    t = Tower()
    sd = {}
    for k, v in w.items():
        k = k.replace("layers.", "stages.").replace("patch_embedder.proj", "proj").replace("patch_embedder.norm", "norm").replace("conv_blocks.", "blocks.")
        k = k.replace("mlp.fc1", "fc1").replace("mlp.fc2", "fc2").replace("post_proj_norm", "post")
        sd[k] = v
    missing, unexpected = t.load_state_dict(sd, strict=False)
    assert not unexpected and not missing, (missing, unexpected)
    return t.to(dtype).eval()
tb, tf = load(torch.bfloat16), load(torch.float32)
bf = lambda a: torch.from_numpy(a.astype(np.int32) << 16).view(torch.float32)
for name in names:
    s = bf(np.fromfile(f"{eo}/{name}.samples.bf16", dtype=np.int16)).view(1, -1)
    e = bf(np.fromfile(f"{eo}/{name}.rows.bf16", dtype=np.int16)).view(-1, ac["out_hidden_size"])
    with torch.no_grad():
        ob, of = tb(s.to(torch.bfloat16)).float()[0], tf(s)[0]
    rel = lambda a, b: float((a - b).abs().max() / b.abs().max())
    cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1)
    print(f"{name}: {s.shape[1]} samples, {e.shape[0]} tokens (the modules' {of.shape[0]}); the rows: the engine from the modules in f32 {rel(e, of):.3e}, from them in bf16 {rel(e, ob):.3e}, "
          f"the modules' bf16 from their f32 {rel(ob, of):.3e}; cosine a row to the f32: the engine mean {float(cos(e, of).mean()):.6f} least {float(cos(e, of).min()):.6f}, "
          f"the modules' bf16 mean {float(cos(ob, of).mean()):.6f} least {float(cos(ob, of).min()):.6f}")
