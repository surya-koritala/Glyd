- `glyd-engine rangeworker` runs its range of a model's layers on a Mac's Apple GPU (the Metal backend), so a Mac can be a stage of a
  pipeline. Its boundary is one bf16 tensor of hidden rows a step (`describe` says so), its device the Apple GPU with its memory and
  working-set limit. Greedy only for now: sampling and verify chunks are refused in words on a Mac. `glyd-engine rangecheck --workers`
  checks it on a Mac: the stages in one process and as worker processes against the whole model on the Apple GPU. A failed or
  late pass on the Apple GPU ends the worker after its reply, so a cluster sees a lost worker it can start again.
