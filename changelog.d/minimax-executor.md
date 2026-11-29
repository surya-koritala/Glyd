- MiniMax's layout runs on the engine's executor in bf16: norms times one plus their weight, grouped-query attention sparse by the indexer that keeps
  blocks of positions by their best key (a choice a key head: the query heads of a key head attend to the blocks its index head keeps, the query's own
  block always among them), the SwiGLU whose gate's sigmoid has a gain and whose up is shifted by 1 (in the dense MLPs, the experts and the shared
  expert), and sigmoid-routed experts with a choice bias beside a shared expert, their sum scaled. A small random model of the layout is a case of the
  logits checks and of `kindcheck`, held to the CPU reference on its routers' choices and its index heads' picks.
- A sparse layer of this kind runs on the attention kind's own kernels and keeps its keys and values in bf16 pages; a window or sinks on such a layer are
  refused by name. The same SwiGLU with no gate, or with its limit on the activated gate, is refused by name.
- MiniMax as released is not in the table of what the engine runs: its config lowers whole, but its routers are stored in fp32, which the loader of the
  experts does not read yet, and no GPU has loaded its FP8 products or its 4-bit experts. Its vision tower and its draft model are not read.
