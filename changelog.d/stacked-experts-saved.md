- The lossy levels (kestrel, linnet, wren) of the families whose releases stack a layer's experts in one tensor a matrix run: Granite Swash with
  experts (its stacks as stored), Ergo (each expert's matrix stored turned), Inkling (its gate and up rows interleaved, beside the experts every
  token takes) and Intern-S2 (its banks of experts several layers read). `glyd-engine pack` saves each expert's rows cut from its stack as a pack of
  its own, as it saves the experts of a release that stores a tensor an expert, and the loaders read those saves by where each expert's rows are in
  the stack; `glyd fit` plans these levels where they fit (Intern-S2-Mobius at wren on a 24 GB card, granite-swash-3b-a600m at every level on
  every preset GPU). Ergo's experts, each normed by its own weight, keep their second matrices in the block layout at these levels. The saves of the
  families that already saved are the same files as before.
  Checked on a small random model of each layout against the release's own weights by the GPU job's `levelcheck`; no GPU has loaded a release at these levels.
