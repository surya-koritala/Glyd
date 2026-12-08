# Ground truth from the release's own processor and model class (transformers 5.18.0), for the engine's unit tests.
import sys, json, hashlib, itertools, torch, numpy as np
from transformers import AutoProcessor, AutoConfig
from transformers.models.minicpmv4_7.modeling_minicpmv4_7 import MiniCPMV4_7Model
from PIL import Image
m, shapes = sys.argv[1], sys.argv[2]
p = AutoProcessor.from_pretrained(m)
ip = p.image_processor
cfg = AutoConfig.from_pretrained(m)
# (1) grids and crop sizes
sizes = [(500, 375), (800, 600), (448, 448), (449, 449), (1500, 1125), (300, 900), (2000, 300), (1024, 683), (100, 2000), (3000, 40), (60, 60), (640, 480), (1280, 720), (720, 400)]
out = {}
for w, h in sizes:
    r = ip(images=[Image.new("RGB", (w, h))], return_tensors="pt")
    out[f"{w}x{h}"] = {"grid": r["grids"][0], "crops": r["target_sizes"].tolist()}
print("SIZES", json.dumps(out))
# (2) shapes.png digests in the engine's cut, at the release's settings and with scale_resolution 224
def nested(pv, crops, patch=14):
    # pv: [3, 14, L*14] -> per crop patches row-major [n, 3, 14, 14] -> the engine's order
    t = pv[0]
    vals = []
    at = 0
    for gh, gw in crops:
        n = gh * gw
        c = t[:, :, at * patch:(at + n) * patch].reshape(3, patch, n, patch).permute(2, 0, 1, 3)  # [n, 3, 14, 14]
        at += n
        order = []
        for br in range(gh // 4):
            for bc in range(gw // 4):
                for q in range(4):
                    for i in range(4):
                        order.append((br * 4 + q // 2 * 2 + i // 2) * gw + bc * 4 + q % 2 * 2 + i % 2)
        vals.append(c[order])
    return torch.cat(vals).to(torch.bfloat16).view(torch.int16).numpy().astype("<i2").tobytes()
img = Image.open(shapes)
for scale in (448, 224):
    r = ip(images=[img], scale_resolution=scale, return_tensors="pt")
    crops = r["target_sizes"].tolist()
    print("DIGEST", scale, r["grids"][0], crops, hashlib.sha256(nested(r["pixel_values"].float(), crops)).hexdigest())
# (3) canvas positions of three prompts, on the CPU and on the GPU
model = object.__new__(MiniCPMV4_7Model)
torch.nn.Module.__init__(model)
model.config = cfg
def prompt(msgs, imgs):
    text = p.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    r = p(images=imgs, text=[text], return_tensors="pt")
    return r
def rle(ids):
    return [[k, len(list(g))] for k, g in itertools.groupby(ids)]
cases = {
    "one": ([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe it."}]}], [Image.new("RGB", (800, 600))]),
    "two": ([{"role": "user", "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Which?"}]}], [Image.new("RGB", (1500, 1125)), Image.new("RGB", (500, 375))]),
    "later": ([{"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": [{"type": "text", "text": "And this?"}, {"type": "image"}]}], [Image.new("RGB", (300, 900))]),
    "wide": ([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read."}]}], [Image.new("RGB", (2000, 300))]),
}
for name, (msgs, imgs) in cases.items():
    r = prompt(msgs, imgs)
    ids = r["input_ids"]
    res = {}
    for dev in ("cpu", "cuda"):
        pos, delta = model.get_rope_index(ids.to(dev), mm_token_type_ids=r["mm_token_type_ids"].to(dev), target_sizes=r["target_sizes"].to(dev))
        pos = pos[:, 0, :].cpu().T.tolist()
        res[dev] = (hashlib.sha256(";".join(f"{a},{b},{c}" for a, b, c in pos).encode()).hexdigest(), int(delta[0, 0]) + ids.shape[1], pos)
    print("CANVAS", name, json.dumps({"rle": rle(ids[0].tolist()), "crops": r["target_sizes"].tolist(), "cpu": res["cpu"][:2], "cuda": res["cuda"][:2], "same": res["cpu"][2] == res["cuda"][2]}))
