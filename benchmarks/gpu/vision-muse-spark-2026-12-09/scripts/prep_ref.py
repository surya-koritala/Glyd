# Muse Glimmer's (= Muse Spark's) processor arithmetic and its patch-table taps, from the installed transformers: the values the engine's unit tests hold.
import hashlib, itertools, json, sys
import torch
from PIL import Image
from transformers.models.muse_glimmer import image_processing_muse_glimmer as ipm
from transformers.vision_utils import get_vision_interpolation_indices_and_weights

out = {}
# smart_resize's grids (blocks of 28 pixels, up to 4096 blocks), on sizes square, wide, tall, past the cap, tiny
sizes = [(1000, 1000), (230, 320), (420, 150), (400, 720), (3000, 4000), (4000, 3000), (10, 10), (28, 28), (100, 5000), (1080, 1920), (512, 512), (777, 333)]
out["grids"] = [[h, w, *[x // 28 for x in ipm.smart_resize(h, w, 28, 4096)]] for h, w in sizes]
out["grids256"] = [[h, w, *[x // 28 for x in ipm.smart_resize(h, w, 28, 256)]] for h, w in sizes]
# the table's taps and weights of grids crossed, as the patch embedder asks for them
taps = {}
for gh, gw in [(6, 10), (10, 6), (4, 4), (2, 8)]:
    g = torch.tensor([[1, gh, gw]])
    idx, wt = get_vision_interpolation_indices_and_weights(g[:, [0, 2, 1]], num_grid_per_side=4, mode="bilinear", align_corners=False, spatial_merge_size=1, padding="zeros")
    taps[f"{gh}x{gw}"] = [[int(i) for i in idx[k]] + [float(w) for w in wt[k]] for k in range(gh * gw)]
out["taps"] = taps
# the pixels of a picture at the release's settings, in the engine's order (blocks of 2 x 2 patches in row order, each patch's frames then channels)
p = ipm.MuseGlimmerImageProcessor(patch_size=14, temporal_patch_size=2, merge_size=2, max_image_tokens=4096, image_mean=[0.5] * 3, image_std=[0.5] * 3, resample=1)
for path in sys.argv[1:]:
    img = Image.open(path).convert("RGB")
    r = p(images=[img], return_tensors="pt")
    pv, (t, gh, gw) = r["pixel_values"], r["image_grid_thw"][0].tolist()
    order = [(br * 2 + ir) * gw + bc * 2 + ic for br in range(gh // 2) for bc in range(gw // 2) for ir in range(2) for ic in range(2)]
    b = pv[order].to(torch.bfloat16).view(torch.int16).numpy().tobytes()
    out[path] = {"grid": [gh, gw], "tokens": gh * gw // 4, "sha256": hashlib.sha256(b).hexdigest(), "size": list(img.size)}
print(json.dumps(out))
