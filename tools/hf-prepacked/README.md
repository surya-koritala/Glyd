# Pre-packed 2026 models for Hugging Face (glyd/<model>): the 2026-10-06 run

The pipeline that made these saves (`python -m glyd_gpu pack` on a pod, a check and a card in Python, an upload) ran on the Python
package `glyd_gpu`, which was removed in v0.36.0, and went with it; it is in the releases before it. A `glyd/<model>` repo is made
now by `glyd-engine ship MODEL LEVEL DIR` (`glyd-engine/src/ship.rs`): the source downloaded, packed at the level, verified bit for bit,
measured through `serve`, a lossy level's quality card made, the repo's card written (`glyd-engine/src/ship_card.md.j2`) and, with
`--repo glyd/NAME`, uploaded.

`results/` keeps what the 2026-10-06 run measured, per model (`results/README.md`): glyd 0.29.0 on an A100-SXM4-80GB, each save
loaded as saved with verify, one greedy chat answer, `glyd verify`.
