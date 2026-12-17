- `glyd-engine fit MODEL --machine FILE` plans a machine file of Apple GPUs (a cluster of Macs, as `glyd cluster` writes
  it) instead of refusing it: one stage a Mac on the Metal backend, sized as that backend holds the model (a release's
  own weights, f16 and f32 matrices as f32, a save's packs as saved), keys and values in f32 for every session, and the
  process's own, within each Mac's working-set limit and its free memory less the margin kept for the system, counted
  once. Every weight is resident; a model that does not fit is refused with each stage's numbers.
