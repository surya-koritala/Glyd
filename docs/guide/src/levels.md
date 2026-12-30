# Choosing a level

A level is how a model's weights are stored on the GPU. You pick one with a tag: `glyd run Qwen/Qwen3.8-27B:linnet`.
`fit` lists every level and picks the first that fits: lossless if it fits, then the highest lossy level that does, then
experts in RAM for a mixture of experts, then the last layers in RAM for a dense model
([below](#a-dense-model-larger-than-the-gpu)). `--lossy` is the same as `:kestrel`.

With no tag, `run`, `serve` and `prepare` take the level `fit` picks, without asking: penguin where it loads on this computer,
else the first lossy level that does. Where that is a lossy level, one of the first lines says so, and why each level above it did not
load where the planner said. `glyd fit granite4.2:8b --machine rtx4060-laptop` (an 8 GB card) prints:

```text
No level was named: granite-4.2-8b runs at the wren level, which is lossy (about 4.5 bits a weight, not the release's
weights bit for bit): the first of its levels that loads on this machine. Name a level to hold it:
ibm-granite/granite-4.2-8b:wren
```

A level you name is that level or a refusal, never another: `MODEL:penguin` runs lossless or stops and says which level loads.

| Level | Bits a weight | Lossless | What it is |
| :--- | :--- | :--- | :--- |
| penguin | about 10.8 | yes | The release's weights, bit for bit, packed smaller than bf16. |
| kestrel | 6.5 | no | The closest lossy level. |
| linnet | 5.5 | no | Smaller again. |
| wren | 4.5 | no | The smallest dense level. Exact on a quantization-aware checkpoint (Google's `-qat-` releases). |
| hummingbird | 2 to 3 on the experts | no | A mixture of experts' experts at 2 to 3 bits by use. Pre-packed, or made by the first run at this level (Qwen4). |

Which families run at which level is on the [Models](models.md) page. A level a family does not run is refused.

## A dense model larger than the GPU

A mixture of experts larger than the GPU's memory keeps its experts in the computer's memory. A dense model has no experts, so where
no level of it fits the GPU, Glyd keeps the matrices of its last layers in the computer's memory and copies each layer to the GPU
before it runs, for every token. The answers are the same as with the whole model on the GPU, bit for bit; the speed is not, since
every token reads those layers over the link.

- With no level named, it runs at the level that keeps the fewest bytes there (the lowest one, wren, as a rule). A level you name is
  held, with more layers in the computer's memory.
- `fit` shows the step with the layers, their size and what the planner expects it to cost. `run` asks before it takes the step;
  `serve` and a `run` with no terminal take it only with `--yes` (or `GLYD_DEGRADE=yes`).
- The computer's memory must hold those layers, about 1 GiB more for the server and the margin kept for the system
  (`--host-margin GIB`); if it does not, the refusal says how much is missing.
- It is for the dense models of the plain dense kind (Llama's, Mistral's and Qwen's dense decoders) and of the families of the
  described layers (Granite, Domyn Edge, Ricursive, Muse Glimmer and the others the engine reads from their description alone)
  at every level, penguin too (its lossless packs are copied as they are), and for the Qwen3.5 layout's dense models (Qwen3.5,
  Qwen3.6, Qwen3.8) at kestrel, linnet and wren; on one GPU. A model of looped depth (Nanbeige, Dory) keeps every layer on the
  GPU, since each pass runs the same matrices again; so does penguin of a model released in FP8, whose matrices it holds as
  released (its lossy levels have the step). Gemma 4, the Qwen3.5 layout at penguin and several GPUs do not have it yet.

- A server keeps more layers there than a run of one prompt: its users' states share the GPU with the model.

Qwen3.8-27B on an RTX 4080 SUPER (16 GB): `glyd run` at wren with the last 10 of 64 layers (2.0 GiB) in the computer's memory
made about 9.6 tokens/s; `glyd serve` for 4 users kept 20 layers (4.0 GiB) there and made about 5.4 tokens/s for one user.
Granite 4.2 30B (16.6 GB at wren) on the same card: `glyd run` with no level named takes wren with the last 17 of 64 layers (4.0
GiB) in the computer's memory and answers; `fit` lists penguin, kestrel and linnet too, with 46, 32 and 25 layers there.

## How to choose

1. Run `glyd fit MODEL`. It lists every level with its size on your GPU and says which fit.
2. Take penguin if it fits. The weights are the release's, bit for bit.
3. If not, take the highest level that fits. Each step down changes more of the model's answers than the one above it.
4. For code and long tool loops, stay at kestrel or above where you can.

## A pack with codes chosen for the model's own inputs

At kestrel, linnet and wren each weight is stored as the nearest code of its block. `glyd pack` can choose the codes another way:

```bash
glyd pack Qwen/Qwen4-35B-A3B OUT --level wren --calibrate
glyd serve OUT
```

With `--calibrate` the model first reads some texts on the GPU, and Glyd adds up what each matrix is given there. It then rounds the
matrix a few columns at a time, those with the largest inputs first, and makes up for each step's error in the columns still to come
(the method is GPTQ's: Frantar and others, 2022). What counts is then how much the matrix's products of real inputs change, and not
how much each weight does.

- The pack has the size, the format and the speed of a plain one of the level, and `run`, `serve`, `fit` and `verify` take it as any other.
- It is off unless asked for. Without `--calibrate` a pack is the same as before, byte for byte.
- The command says before it begins what the pack takes on the disk, and refuses where there is no room for it. `glyd fit MODEL:LEVEL` says
  it beforehand for a release on this computer (`pack` in its JSON), with or without a calibration the same.
- It needs a GPU. A model larger than the GPU keeps its experts in the computer's memory while it reads the texts, as `run` does.
- Some matrices keep the nearest codes: the embedding, the output layer, a draft head, the experts of a model that narrows their input
  (Nemotron 3 Super), and any expert that no token of the texts chose, for nothing went through it to round it by. The command prints
  which, and how many experts were not chosen.
- The texts come with Glyd, about 45,000 tokens: pages of *A Tale of Two Cities*, *The Adventures of Sherlock Holmes*, *On the Origin of
  Species* and *Pride and Prejudice*, which are in the public domain, parts of Glyd's documents, and code, tables and conversations
  written for this. `--texts FILE` gives others: a JSON list of lists of the model's token ids. More text reaches more of a model's experts.
- `glyd.json` in the pack records the calibration: the texts' tokens, the matrices rounded so, and their error beside the nearest codes'.

`--parts TABLE` says the level of each kind of part, with or without `--calibrate`:

```bash
glyd pack Qwen/Qwen4-35B-A3B OUT --level wren --parts mlp=wren,rest=kestrel --calibrate
```

The table has a `KIND=LEVEL` for each kind that is named, with commas between them: `shared` (a shared expert), `mlp` (the feed-forwards),
`attention`, `recurrent` (the linear attention and other recurrent layers), `embedding`, `head`, and `rest`, everything the others leave, which
is always needed. A model's routed experts are at `--level`. The line above keeps the experts in four bits a weight and everything else in six, as Nemotron and Qwen4 have it at wren
with no table named: the matrices that every token goes through lose less, in a pack a little larger than one in four bits throughout. The pack says its table in `glyd.json`, and `run`
and `serve` read it from there.

A kind of part can be at penguin too, which keeps the release's own values: `--parts mlp=wren,rest=penguin`. The pack holds those matrices in
16 bits, and `run` and `serve` pack them without loss as the model loads, so the pack is larger on the disk than on the GPU and takes longer to
load.

How close such a pack is to the release is measured as any level's is ([below](#what-each-costs)): make its card before you rely on it.

## What lossless means

At penguin every weight is the release's, bit for bit: `glyd verify` checks a pack tensor by tensor against the release's sha256.
The arithmetic is bf16 where the release's other bf16 readers round, except the logits, which are float32: the head's sums as they
are. That does not make the logits another engine's to the bit: no two bf16 readers agree to the bit, since each rounds in its own
places and sums in its own order. Measured on one release (a dense model of 3B parameters, 256 places of a text) while Glyd still
wrote its logits in bf16, as the KL of each reader's next-token distribution from the model computed in float32 on the same
tokens: Glyd at penguin 8.7e-4; transformers in bf16 9.2e-4 with its default attention and 9.8e-4 with its eager one. About 3.5e-4
of each is the logits being written in bf16 at all. Glyd is 1.8e-3 from transformers in bf16, and transformers' two attentions are
1.6e-3 from each other. Wherever float32's likeliest token leads by more than 0.1, Glyd's is the same token (232 places of 232);
at 6 of the other 24 it is another token. The record is `benchmarks/gpu/rtx4080s-lossless-bound-2026-12-06`: one model measured
this way, on one GPU.

## What each costs

`fit` shows the memory for your GPU ([First run](first-run.md) has an example), and under the plan each level's quality against the
lossless level of the same model: its quality card's figures where one was measured, or "not measured". A pack of a lossy level is published only
with a card that passes the level's bar ([docs/quality.md](https://github.com/surya-koritala/Glyd/blob/main/docs/quality.md)). Quality is measured as the KL divergence of
the model's next-token distribution from bf16's, and how often its top token is bf16's. To score a level on public
tasks yourself, see [Scoring a model with public harnesses](evaluations.md). The records, each with its machine,
build and log, are in [benchmarks/](https://github.com/surya-koritala/Glyd/tree/main/benchmarks): start with
[benchmarks/weights/kld-q56-2026-10-09](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/weights/kld-q56-2026-10-09)
for the dense levels and
[benchmarks/cards](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/cards) for the cards.
