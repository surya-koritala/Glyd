- Step5 (`step5_vl`, and its text model `step5` alone: Step-5-Preview) is a family of the described layers, its text model alone: `glyd fit` and
  `run` take the release at penguin. 92 layers, three sliding then one full, every attention grouped-query with its queries and keys normed a head
  and a gate of a value a head, the sliding layers over a window with their own head count, a rotary a layer type; a dense MLP in the first three
  layers and the last, sigmoid-routed experts with a choice bias beside a shared expert in the others, every SwiGLU held to its limit on the
  activated gate. Its vision encoder, its projector, a vector a full layer that the family's reader loads and never reads, and its three draft
  layers are left by name: it reads no images.
- A new form of the indexer kind, the indexer over closed regions (`IndexForm::Regions`), written from vLLM's two readers of the family: index
  queries, one key a token, a gate a channel of that key and a weight an index head, four products of the layer's input; the queries RMS-normed and
  the key LayerNormed, their first channels turned by a rotary of the layer's theta over those channels alone; a closed region of positions one key,
  its tokens' keys weighed a channel by the softmax of their gates; each key-value head's group of index heads keeping the best regions by the sum of
  its heads' weighted ReLU scores (equal scores the earlier region), and the query's own region whatever it scores. While a query's closed regions
  number no more than it keeps (4,104 positions as released: 512 regions and the query's own, of 8) the layer is the attention over every key.
- The indexer rounds as the model does. The release's own code computes the scores on rounded values and says so: the rounding "is part of the
  semantics and not an optimization we can decline". As the release's `inference/kernel.py` has it: the index products, the norms' weights, each
  normed value, the rotary's cos and sin and each turned value are bf16; a region's summary is computed in fp32 (every gate less the region's
  largest, a channel with no weight left 0), rounded to bf16 and that to FP8 (E4M3, no scale; to nearest, ties to even, held to 448), and held so;
  a query is scored as its E4M3 value; a score is fp32 (products of E4M3 values, the ReLU, the head's weight, the sum over a group's heads) and is
  not rounded. The key's LayerNorm takes its variance as the release does (the mean square less the mean's square). The kind's text says what is
  rounded where, and what is not the release's: the order of an fp32 sum its file leaves to its compiler, and a value past FP8's range, which the
  release does not hold to 448 and Glyd does (no normed value is that large unless a norm's weight is near thirty).
- Step5's full layers run their sparse attention on the GPU at any length: each full layer's indexer runs by that rule, and the attention reads
  the masks of the regions kept, as it reads the block-max indexer's. Three new kernels (`qx_rg_prep`, `qx_rg_sum`, `qx_rg_pick`: the queries, keys
  and gates; a region's summary; the pick); the attention kernels are unchanged. `glyd fit` and `run` plan Step-5-Preview at its own longest
  context (1,048,576 tokens).
- A token's key and gate and a region's summary are held beside a full layer's keys and values and are counted: 1,664 bytes a token a full layer
  as released (a key of 256 in fp32, its gate in bf16, a summary of 256 in fp32 over 8 positions; the values they hold are bf16's and E4M3's).
  These rings are paged, kept, shared and found by name as the keys and values are: a region's summary lies in the block of its own positions.
- What does not run such a layer says so in words: every lowering but the dense one; a full layer with a window, sinks or another layer's keys beside
  its indexer, a rotary whose frequencies a scaling changes, index heads that are no multiple of 32 or regions whose positions do not divide a
  block of 16. As with the block-max indexer, the masks are the bf16 attention kernels' alone: such a layer's keys and values are not held in 12-bit
  pages, and a draft model's verifying pass refuses a model with one.
- A layer's routed experts held as stacks that are the parts of each expert's matrix (the release's `moe.gate_proj.weight` and `moe.up_proj.weight`,
  each [experts, rows, cols]) are one role of a description: each expert's rows of the one, then of the other. The CPU reference and the experts'
  loader read them so, by their ranges of the files. A release of these layers in bf16 is planned and loads, and its lossy levels come through the
  stacked-experts saves, a pack an expert: a save of the small model at kestrel, linnet and wren loads as its source does.
- Step-5-Preview's routed experts load as released at penguin. In 85 of its 88 layers of experts they are three stacks a layer in FP8 (E4M3) with an
  fp32 scale a block of 128 x 128 of each expert's matrix; a weight there is its code times a scale that bf16 does not hold exactly, so the stacks are
  never decoded to bf16. The experts' FP8 holding, which read a tensor an expert, reads an expert's rows of each stack and its rows of the stack's
  scales by their ranges of the files (the gate's and the up's stacks one role), and holds the bytes bit for bit with the scales in the product,
  beside the bf16 shared expert, the sigmoid router with its choice bias and the limit on the activated gate. No kernel changed for it: the FP8
  experts' path already ran each of these. The products take exact activations, as the engine's other FP8 matrices do. The layers the release
  keeps in bf16 load as bf16.
- A block level of such stacks (kestrel, linnet, wren) is refused in words by `fit`, `run`, the loader and a save: the bf16 nearest each weight is
  not the release's weight, and no save of these stacks is made yet.
- `glyd fit` sizes those stacks as stored: the FP8 format's share of their bytes and their scales, not bf16 matrices. Step-5-Preview's weights at
  penguin are 554.3 GB (a bf16 sizing gives 808.3); at 4,096 tokens of context it takes about 519.2 GiB of GPU memory, which no preset machine
  holds (a laptop's RTX 4060, an RTX 4080 SUPER, an RTX 4090, an L4, an H100), and `fit` says so.
- The CPU reference computes the model at any length and is held by tests written by hand: a region's summary, a group's choice, a layer against
  its parts (bit for bit the attention over the keys each key-value head's group kept); the rounding of a summary, a query and a score (ties, the
  largest value, the smallest); and that on 512 tokens the regions kept are not the ones f32 keeps (16 of 64 queries, 13 of them where the f32
  scores are more than a hundredth of the best apart). It reads a stack of experts in FP8 with its block scales, each expert with its own grid: a
  weight is the fp32 nearest its code's value times its scale, rounded once (the product is not exact in fp32 where the scale is no power of two;
  a test holds it to the exact product's rounding), and no bf16 of it.
- Three small random models are cases of the logits checks and of `kindcheck`, their fixtures the CPU reference's: `step5` (its index heads keep
  every region at the case's length), `step5-released` (one sparse layer's stacks FP8 with block scales, the other's bf16, as the release mixes
  them; held on its routers' choices) and `step5-sparse` (2 closed regions of 4 positions kept beside the query's own, so that every key-value
  head leaves whole regions out from the thirteenth token on; a host test holds that its reference leaves regions out and that the same model
  attending to every key is ten times past the fixture's bound).
- An RTX 4080 SUPER ran the three cases: `logitscheck` and `kindcheck` pass (on `step5-sparse` the engine held to the reference on the engine's own
  choices, each pick apart judged by the reference's rule on the engine's own index queries, weights and summaries: every one the reference's
  choice there), and `usercheck step5-sparse --users 4` and `keepcheck step5-sparse` (also with the host tier) pass. With the E4M3 rounding left
  out of the kernels alone both checks fail on `step5-sparse` (36 picks 1e-2 or more from the reference's rule on the engine's own inputs; two
  attention layers past their bound), and a deliberate fault in the pick (the region after the chosen one kept) fails both. CI's GPU job runs the
  three cases' logits check and `kindcheck`. No GPU has loaded Step-5-Preview.
