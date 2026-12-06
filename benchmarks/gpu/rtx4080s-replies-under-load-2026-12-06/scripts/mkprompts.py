#!/usr/bin/env python3
"""The prompts of this record as token ids of one model's tokenizer: slices of the repository's own documentation (docs/*.md and
glyd-engine/docs/*.md at the commit measured, joined in name order), so that every engine is fed the same ids and no engine's tokenizer is in
the comparison. Run with the `tokenizers` library of the Python environment already on the machine.

usage: mkprompts.py TOKENIZER.json SRC_DIR OUT.json

long: 6 prompts of 6,000 ids, each a different stretch of the text; short: 126 prompts of 100 ids, each a different stretch after those.
Each begins with whatever the tokenizer puts before a text (a begin-of-sequence token where it has one) and counts it in its length.
"""
import glob, json, sys
from tokenizers import Tokenizer

tok_path, src, out = sys.argv[1:4]
LONG, SHORT, N_LONG, N_SHORT = 6000, 100, 6, 126
tok = Tokenizer.from_file(tok_path)
text = "".join(open(f, encoding="utf-8").read() for f in sorted(glob.glob(src + "/docs/*.md")) + sorted(glob.glob(src + "/glyd-engine/docs/*.md")))
ids = tok.encode(text, add_special_tokens=False).ids
head = tok.encode("", add_special_tokens=True).ids
need = N_LONG * (LONG - len(head)) + N_SHORT * (SHORT - len(head))
assert len(ids) >= need, (len(ids), need)
at, long_, short = 0, [], []
for _ in range(N_LONG):
    long_.append(head + ids[at:at + LONG - len(head)])
    at += LONG - len(head)
for _ in range(N_SHORT):
    short.append(head + ids[at:at + SHORT - len(head)])
    at += SHORT - len(head)
assert len({p[len(head)] for p in long_}) > 1 and all(len(p) == LONG for p in long_) and all(len(p) == SHORT for p in short)
json.dump({"long": long_, "short": short}, open(out, "w"))
print(f"{tok_path}: {len(text)} bytes of text, {len(ids)} ids, {len(head)} before a text ({head}), {N_LONG} prompts of {LONG}, {N_SHORT} of {SHORT}; "
      f"first ids of the short prompts differ in {len({tuple(p[len(head):len(head) + 3]) for p in short})} of {N_SHORT}")
