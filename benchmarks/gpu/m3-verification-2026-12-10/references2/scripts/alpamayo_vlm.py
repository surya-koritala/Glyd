# Alpamayo 2 Edge's vision-language model as a Cosmos3-Edge checkpoint, for a reference engine that reads Cosmos3-Edge (vLLM's cosmos3_edge.py) and
# has no reader of the policy: the release's own tensors, bit for bit, under the names of Cosmos3-Edge's own release (its text model's diffusers names:
# layers.N.self_attn.to_q/to_k/to_v/to_out, layers.N.mlp.up_proj/down_proj, embed_tokens, norm, lm_head; the vision tower and projector under
# model.visual. and model.projector.), the action expert ("expert.") left out. config.json is the release's vlm_config; the tokenizer, chat template
# and processor files are the release's. Run with python -I in the reference's image; it reads nothing of the release but its safetensors and JSON.
# usage: python3 -I alpamayo_vlm.py SNAPSHOT OUT_DIR
import json, os, re, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file

snap, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(os.path.join(snap, "config.json")))
vlm = dict(cfg["vlm_config"])
vlm["architectures"] = ["Cosmos3EdgeForConditionalGeneration"]
json.dump(vlm, open(os.path.join(out, "config.json"), "w"), indent=2)
for f in ["generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "processor_config.json"]:
    if os.path.exists(os.path.join(snap, f)):
        shutil.copy(os.path.join(snap, f), os.path.join(out, f))
PROJ = {"q_proj": "to_q", "k_proj": "to_k", "v_proj": "to_v", "o_proj": "to_out", "fc1": "up_proj", "fc2": "down_proj"}


def name(k):
    if k == "vlm.lm_head.weight":
        return "lm_head.weight"
    if k.startswith("vlm.model.visual.") or k.startswith("vlm.model.projector."):
        return k[len("vlm."):]
    m = re.fullmatch(r"vlm\.model\.language_model\.(.*)", k)
    if not m:
        return None
    rest = m.group(1)
    m = re.fullmatch(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.weight", rest)
    if m:
        return f"layers.{m.group(1)}.{m.group(2)}.{PROJ[m.group(3)]}.weight"
    return rest


kept, dropped, names = 0, 0, {}
for f in sorted(x for x in os.listdir(snap) if x.endswith(".safetensors")):
    tensors = {}
    with safe_open(os.path.join(snap, f), "pt") as r:
        for k in r.keys():
            n = name(k)
            if n is None:
                dropped += 1
                continue
            tensors[n] = r.get_tensor(k)
            names[k] = n
            kept += 1
    if tensors:
        save_file(tensors, os.path.join(out, "model-" + f), metadata={"format": "pt"})
json.dump(names, open(os.path.join(out, "renamed.json"), "w"), indent=0)
print(f"kept {kept} tensors (renamed, renamed.json), left out {dropped} (the action expert's)")
