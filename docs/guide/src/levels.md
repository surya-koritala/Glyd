# Choosing a level

A level is how a model's weights are stored on the GPU. You pick one with a tag: `glyd run Qwen/Qwen3.8-27B:linnet`.
`fit` lists every level and picks the first that fits: lossless if it fits, then the highest lossy level that does, then
experts in RAM for a mixture of experts. `--lossy` is the same as `:kestrel`.

With no tag, `run`, `serve` and `prepare` take the level `fit` picks, without asking: penguin where it loads on this computer,
else the first lossy level that does. Where that is a lossy level, one of the first lines says so, and why:

```text
No level was named: gemma-4-12B-it runs at the kestrel level, which is lossy (about 6.5 bits a weight, not the release's
weights bit for bit): the first of its levels that loads on this machine (penguin: ...). Name a level to hold it:
google/gemma-4-12B-it:kestrel
```

A level you name is that level or a refusal, never another: `MODEL:penguin` runs lossless or stops and says which level loads.

| Level | Bits a weight | Lossless | What it is |
| :--- | :--- | :--- | :--- |
| penguin | about 10.8 | yes | The release's weights, bit for bit, packed smaller than bf16. |
| kestrel | 6.5 | no | The closest lossy level. |
| linnet | 5.5 | no | Smaller again. |
| wren | 4.5 | no | The smallest dense level. Exact on a quantization-aware checkpoint (Google's `-qat-` releases). |
| hummingbird | 2 to 4 on the experts | no | A mixture of experts' experts at 2 to 4 bits by use. Pre-packed. |

Which families run at which level is on the [Models](models.md) page. A level a family does not run is refused.

## How to choose

1. Run `glyd fit MODEL`. It lists every level with its size on your GPU and says which fit.
2. Take penguin if it fits. The weights are the release's, bit for bit.
3. If not, take the highest level that fits. Each step down changes more of the model's answers than the one above it.
4. For code and long tool loops, stay at kestrel or above where you can.

## What lossless means

At penguin every weight is the release's, bit for bit: `glyd verify` checks a pack tensor by tensor against the release's sha256. The
arithmetic is bf16 where the release's other bf16 readers round, and the logits are bf16. That does not make the logits another
engine's to the bit: no two bf16 readers agree to the bit, since each rounds in its own places and sums in its own order. Measured on
one release (a dense model of 3B parameters, 256 places of a text), as the KL of each reader's next-token distribution from the model
computed in float32 on the same tokens: Glyd at penguin 8.7e-4; transformers in bf16 9.2e-4 with its default attention and 9.8e-4
with its eager one. About 3.5e-4 of each is the logits being written in bf16 at all. Glyd is 1.8e-3 from transformers in bf16, and
transformers' two attentions are 1.6e-3 from each other. Wherever float32's likeliest token leads by more than 0.1, Glyd's is the same
token (232 places of 232); at 6 of the other 24 it is another token. The record is
`benchmarks/gpu/rtx4080s-lossless-bound-2026-12-06`: one model measured this way, on one GPU.

## What each costs

`fit` shows the memory for your GPU ([First run](first-run.md) has an example), and under the plan each level's quality against the
lossless level of the same model: its quality card's figures where one was measured, or "not measured". A pack of a lossy level is published only
with a card that passes the level's bar ([docs/quality.md](https://github.com/surya-koritala/Glyd/blob/main/docs/quality.md)). Quality is measured as the KL divergence of
the model's next-token distribution from bf16's, and how often its top token is bf16's. The records, each with its machine,
build and log, are in [benchmarks/](https://github.com/surya-koritala/Glyd/tree/main/benchmarks): start with
[benchmarks/weights/kld-q56-2026-10-09](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/weights/kld-q56-2026-10-09)
for the dense levels and
[benchmarks/cards](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/cards) for the cards.
