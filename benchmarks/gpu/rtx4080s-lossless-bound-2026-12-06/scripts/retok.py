# The text of the Granite records 804 real tokens, read again by another releases tokenizer: 15 sequences of 50 tokens (a prompt of 34, 16 given).
# usage: retok.py GRANITE_SNAPSHOT IDS.txt OTHER_SNAPSHOT OUT.txt
import sys
from tokenizers import Tokenizer
g = Tokenizer.from_file(sys.argv[1] + "/tokenizer.json"); o = Tokenizer.from_file(sys.argv[3] + "/tokenizer.json")
text = g.decode([int(x) for x in open(sys.argv[2]).read().split(",")], skip_special_tokens=True)
ids = o.encode(text, add_special_tokens=False).ids
assert len(ids) >= 750, len(ids)
open(sys.argv[4], "w").write("".join(",".join(map(str, ids[k * 50:(k + 1) * 50])) + "\n" for k in range(15)))
print(len(text), "characters,", len(ids), "tokens; begins:", repr(text[:80]))
