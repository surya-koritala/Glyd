# The pixel tensor of each picture as transformers 5.18.0's PixtralImageProcessor (its torchvision resize) reads it with the release's settings and the
# engine's longest side (1,024: the side of the engine's 1,048,576 pixels), cut into patches in the engine's blocks' order, beside the engine's
# (towercheck --patches=1 --out D: D/NAME.patches.bf16): the count of bf16 values with the same bits.
# usage: pixels.py DIR D NAME...   (the pictures img/NAME.png)
import json, sys, numpy as np, torch
from PIL import Image
from transformers import PixtralImageProcessor
d, eo = sys.argv[1], sys.argv[2]
ip = json.load(open(f"{d}/processor_config.json"))["image_processor"]
proc = PixtralImageProcessor(patch_size={"height": 28, "width": 28}, size={"longest_edge": 1024}, image_mean=ip["image_mean"], image_std=ip["image_std"], resample=ip["resample"], do_pad=False)
print(type(proc).__mro__[1].__name__)
for name in sys.argv[3:]:
    img = Image.open(f"img/{name}.png").convert("RGB")
    r = proc(images=[img], return_tensors="pt"); pv = r["pixel_values"]; H, W = [int(x) for x in r["image_sizes"][0]]
    P, m = 14, 2; gh, gw = H // P, W // P
    pt = pv[0, :, :H, :W].reshape(3, gh, P, gw, P).permute(1, 3, 0, 2, 4)
    order = [(br*m+ir, bc*m+ic) for br in range(gh//m) for bc in range(gw//m) for ir in range(m) for ic in range(m)]
    theirs = torch.stack([pt[a, b] for a, b in order]).reshape(-1).to(torch.bfloat16).view(torch.int16).numpy()
    mine = np.fromfile(f"{eo}/{name}.patches.bf16", dtype=np.int16)
    print(name, W, H, mine.size, theirs.size, int((mine == theirs).sum()) if mine.shape == theirs.shape else -1)
