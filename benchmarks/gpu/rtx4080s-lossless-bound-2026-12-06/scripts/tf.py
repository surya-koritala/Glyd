# The release in the installed transformers on the sequences a run of `usercheck --ref` wrote (seqs.txt: a line a sequence, its last T tokens the ones
# given after the prompt): the logits of the T rows a token was chosen from (the prompt's last position, then each given token's but the last), written
# as NAME-I.f32 beside the engine's. usage: tf.py SNAPSHOT DUMPDIR T NAME DTYPE DEVICE [ATTN]
import sys, numpy as np, torch, transformers
snap, d, T, name, dtype, dev = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
attn = sys.argv[7] if len(sys.argv) > 7 else None
kw = {"attn_implementation": attn} if attn else {}
m = transformers.AutoModelForCausalLM.from_pretrained(snap, dtype=getattr(torch, dtype), local_files_only=True, **kw).to(dev).eval()
torch.set_grad_enabled(False)
for i, line in enumerate(open(d + "/seqs.txt")):
    ids = [int(x) for x in line.split(",")]
    fed = ids[:-1]                      # the last given token is chosen, not fed
    out = m(torch.tensor([fed], device=dev)).logits[0, len(fed) - T:]
    assert out.shape[0] == T
    out.float().cpu().numpy().astype("<f4").tofile("%s/%s-%d.f32" % (d, name, i))
print(name, "transformers", transformers.__version__, "torch", torch.__version__, dtype, dev, attn or "default attention", "logits dtype", out.dtype, "sequences", i + 1)
