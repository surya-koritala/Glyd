#!/usr/bin/env python3
"""Step 5's image processing as vLLM's processor of the family does it (its transformers_utils/processors/step3_vl.py, the file given by STEP3_VL), beside
the engine's.
  step5_ref.py crops                    the size cropped, the window and the grid of images of many shapes
  step5_ref.py pixels DIR OUT IMAGE...  the processor's pixels against NAME.patches.bf16 (`towercheck --patches=1 --out OUT`), rounded to bf16, bit for
                                        bit, and the image's place in the text against NAME.json's ids
DIR holds the release's tokenizer.json. The two classes that make the pixels are read out of that file; nothing else of it is run."""
import ast, json, os, sys
from itertools import product
from math import ceil
import numpy as np

src = open(os.environ["STEP3_VL"]).read()
want = {"MAX_IMAGE_SIZE", "ImageWithPatches", "Step3VisionProcessor", "ImagePatcher"}
what = sys.argv[1]
names = {"product": product, "ceil": ceil, "np": np}
class Shape:  # (the arithmetic alone needs no image)
    Image = None
if what == "crops":
    names["Image"] = Shape
    want -= {"Step3VisionProcessor", "ImageWithPatches"}
else:
    import torch, torchvision
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode
    names.update(torch=torch, Image=Image, transforms=transforms, InterpolationMode=InterpolationMode)
tree = ast.parse(src)
of = lambda n: getattr(n, "name", None) or getattr(getattr(n, "target", None), "id", None) or (n.targets[0].id if isinstance(n, ast.Assign) else None)
body = [n for n in tree.body if of(n) in want]
class Bare(ast.NodeTransformer):  # (annotations are not needed)
    def visit_FunctionDef(self, n):
        n.returns = None
        for a in n.args.args:
            a.annotation = None
        return n
exec(compile(ast.fix_missing_locations(ast.Module([Bare().visit(n) for n in body], [])), "step3_vl.py", "exec"), names)
P = names["ImagePatcher"]()
if what == "crops":
    for w, h in ((500, 375), (640, 400), (400, 640), (727, 485), (727, 484), (728, 728), (729, 300), (1008, 1008), (1024, 768), (1110, 604), (1109, 605), (2000, 400),
                 (2600, 600), (3024, 3024), (4000, 3000), (12000, 32), (1000, 20), (90, 30), (120, 25), (32, 32), (28, 900), (3025, 757)):
        a, b = P.get_image_size_for_preprocess(*P.get_image_size_for_padding(w, h))
        win = P.determine_window_size(max(a, b), min(a, b))
        if win:
            c, d = P.get_image_size_for_crop(a, b, win)
            _, grid = P.slide_window(c, d, [(win, win)], [(win, win)])
        else:
            c, d, grid = a, b, (0, 0)
        print(f"        (({w}, {h}), ({c}, {d}), {win}, {grid}),   {P.get_num_patches(w, h)}")
    sys.exit()
model, out, paths = sys.argv[2], sys.argv[3], sys.argv[4:]
V = names["Step3VisionProcessor"](728, "bilinear", 504)
mark = {t["content"]: t["id"] for t in json.load(open(f"{model}/tokenizer.json"))["added_tokens"]}
def cut(x):  # [1, 3, S, S] as patches of 14, blocks of 4 x 4 in row order, a block's patches in theirs, a patch's channels in turn
    g = x.shape[-1] // 56
    x = x[0].reshape(3, g, 4, 14, g, 4, 14).permute(1, 4, 2, 5, 0, 3, 6)
    return x.reshape(-1)
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, PIL {Image.__version__}")
bad = 0
for p in paths:
    stem = os.path.splitext(os.path.basename(p))[0]
    im = Image.open(p).convert("RGB")
    whole, crops, lines = P(im)
    ids = []
    parts = []
    for c, line in zip(crops, lines):
        parts.append(cut(V(c, is_patch=True)["pixel_values"]))
        ids += [mark["<patch_start>"]] + [mark["<im_patch>"]] * 81 + [mark["<patch_end>"]] + ([mark["<patch_newline>"]] if line else [])
    parts.append(cut(V(whole)["pixel_values"]))
    ids += [mark["<im_start>"]] + [mark["<im_patch>"]] * 169 + [mark["<im_end>"]]
    ref = torch.cat(parts)
    g = json.load(open(f"{out}/{stem}.json"))
    raw = np.fromfile(f"{out}/{stem}.patches.bf16", dtype=np.uint16)
    if raw.size != ref.numel():
        print(f"{stem}: FAIL: {len(crops)} crops, {ref.numel()} values; the engine's {g}, {raw.size}")
        bad += 1
        continue
    ours = torch.from_numpy(raw.astype(np.int16)).view(torch.bfloat16).float()
    same = int((ours == ref.to(torch.bfloat16).float()).sum())
    bad += same != ref.numel() or ids != g["ids"]
    print(f"{stem}: {im.size}, {len(crops)} crops, {g['tokens']} tokens: {same} of {ref.numel()} values the processor's rounded to bf16, largest difference from its "
          f"f32 values {float((ours - ref).abs().max()):.6f}; the place in the text ({len(ids)} ids) {'the same' if ids == g['ids'] else 'DIFFERENT'}")
print("PASS" if not bad else f"FAIL {bad}")
