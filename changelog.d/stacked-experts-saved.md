- The families whose releases stack a layer's experts in one tensor a matrix run at penguin and at the lossy levels (kestrel, linnet, wren):
  Granite Swash with experts (its stacks as stored), Ergo (each expert's matrix stored turned), Inkling (its gate and up rows interleaved, beside
  the experts every token takes) and Intern-S2 (its banks of experts several layers read). At penguin `glyd run`, `serve` and `prepare` read such
  a release's own files as stored, each matrix packed as it loads, and write nothing to the cache (Intern-S2's penguin is the dynamic route's). At
  the lossy levels `glyd-engine pack` saves each expert's rows cut from its stack as a pack of its own, as it saves the experts of a release that
  stores a tensor an expert, and the loaders read those saves by where each expert's rows are in the stack; `glyd fit` plans these levels where
  they fit (Intern-S2-Mobius at wren on a 24 GB card, granite-swash-3b-a600m at every level on every preset GPU). Ergo's experts, each normed by
  its own weight, keep their second matrices in the block layout at these levels. The saves of the families that already saved are the same files
  as before.
  Checked on a small random model of each layout: the GPU job's `levelcheck` holds kestrel, linnet and wren to the same model at penguin, and on
  an RTX 4080 SUPER `prepare`, `serve` with one completion of 8 tokens, and `fit` ran at penguin, kestrel and wren. No GPU has loaded a release of
  these families.
