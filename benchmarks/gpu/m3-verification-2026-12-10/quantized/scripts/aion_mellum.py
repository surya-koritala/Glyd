# Aion 1.0's checkpoint as a Mellum checkpoint, for a reference engine that has no reader of Aion (its modeling ships only as the repository's
# Python, which is not run here). Aion's layers are Mellum's with a dense MLP in every layer: Qwen3-style attention (q and k RMS norms with a
# weight a head), a rotary a layer type (yarn on the full layers, plain on the sliding ones; window 2048), a gated SiLU MLP, a tied head; the
# tensor names are the same. transformers' Mellum reads all of it from its config (layer_types, mlp_layer_types, rope_parameters a layer type,
# sliding_window), and vLLM runs Mellum through its transformers backend. So the release's files are linked as they are (the safetensors bit for
# bit, the tokenizer, template and generation config) and config.json is the release's with model_type mellum, the architecture
# MellumForCausalLM, every layer's MLP dense and the remote-code map left out. Run with python -I in the reference's image; it reads only JSON.
# usage: python3 -I aion_mellum.py SNAPSHOT OUT_DIR
import json, os, sys

snap, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
cfg = json.load(open(os.path.join(snap, "config.json")))
cfg.pop("auto_map", None)
cfg["architectures"] = ["MellumForCausalLM"]
cfg["model_type"] = "mellum"
cfg["mlp_layer_types"] = ["dense"] * cfg["num_hidden_layers"]
json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
linked = []
for f in sorted(os.listdir(snap)):
    if f == "config.json" or f.endswith(".py"):
        continue
    if f.endswith((".safetensors", ".json", ".jinja")):
        dst = os.path.join(out, f)
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(os.path.realpath(os.path.join(snap, f)), dst)
        linked.append(f)
print("linked:", " ".join(linked))
print("config:", json.dumps({k: cfg[k] for k in ("architectures", "model_type", "layer_types", "mlp_layer_types", "sliding_window", "rope_parameters")})[:600])
