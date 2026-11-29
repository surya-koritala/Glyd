- An ERNIE 5.5 release runs: `glyd fit`, `run` and `serve` take it at penguin on the executor, its layers in stages over the machine's GPUs where one
  does not hold it, every expert on the GPUs. It is bf16 as released and read as it is stored. Its DSpark drafter is described and not loaded: the
  model runs without it, and drafting with it is refused by name (its targets are read after their layers, which the executor does not do yet).
- `glyd fit` sizes an ERNIE 5.5 release from its files' headers: 599.6 GB of files, 559.6 GB of bf16 without the drafter's 40.0 GB, 403.2 GB
  (375.5 GiB) at penguin, its only level. It plans penguin on a machine of eight H100s, its 43 layers in stages over seven of them, and holds no
  level on one GPU of 16, 24 or 80 GB: the expert cache does not hold its experts yet, so none are kept in the computer's memory. `glyd pack` saves
  no level of it.
- No GPU has loaded a release yet.
