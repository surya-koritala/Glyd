- Step5 (`step5_vl`, and its text model `step5` alone: Step-5-Preview) is described, its text model alone: 92 layers, three sliding then one full,
  every attention grouped-query with its queries and keys normed a head and a gate of a value a head, the sliding layers over a window with their own
  head count, a rotary a layer type; a dense MLP in the first three layers and the last, sigmoid-routed experts with a choice bias beside a shared
  expert in the others, every SwiGLU held to its limit on the activated gate. `glyd run` and `glyd fit` still refuse it, now by the one part the
  executor lacks, the full layers' sparse indexer, by name: the CPU reference computes the model, and no GPU path runs it yet. Its vision encoder, its
  projector, a vector a full layer that the family's reader loads and never reads, and its three draft layers are left by name: it reads no images.
- A new form of the indexer kind, the indexer over closed regions (`IndexForm::Regions`), written from vLLM's two readers of the family: index
  queries, one key a token, a gate a channel of that key and a weight an index head, four products of the layer's input; the queries RMS-normed and
  the key LayerNormed, their first channels turned by a rotary of the layer's theta over those channels alone; a closed region of positions one key,
  its tokens' keys weighed a channel by the softmax of their gates; each key-value head's group of index heads keeping the best regions by the sum of
  its heads' weighted ReLU scores, and the query's own region whatever it scores. It is the f32 form: the readers hold the scored queries and the
  regions' keys in FP8 and round the rest to bf16, so a choice between regions whose scores are near may be another there. While a query's closed
  regions number no more than it keeps (4,104 positions as released) the layer is the attention over every key.
- A layer's routed experts held as stacks that are the parts of each expert's matrix (the release's `moe.gate_proj.weight` and `moe.up_proj.weight`,
  each [experts, rows, cols]) are one role of a description: each expert's rows of the one, then of the other. The CPU reference reads them so, and a
  save's and a plan's walk of a stack's members names them so. The executor's loader of experts does not read that form yet, nor FP8 stacks with an
  fp32 scale a block (the release's layers 3 to 87): both are behind the indexer's refusal.
- The CPU reference is held by tests written by hand (a region's summary, a group's choice, a layer against its parts: bit for bit the attention over
  the keys each key-value head's group kept). A small random model of the layout is a case of the logits checks, its fixture the CPU reference's:
  `logitscheck` skips its levels (no engine yet) and `kindcheck` does not run it, each said by name. No GPU has run the family.
