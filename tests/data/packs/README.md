# Pack-format fixtures

Small saved checkpoints (a tiny Qwen3: one 128-wide layer, random bf16 weights from a fixed seed) that every glyd must keep loading, bit for bit. They are read by
`glyd-gpu/src/save/pack_compat.rs`, which runs in CI on every merge, on the CPU:

- `committed_packs_verify`: `verify` decodes every pack of each directory and compares each tensor with the sha256 that the release that saved it wrote into `glyd.json`
  (the weights for a lossless layout, the decoded weights for a lossy one).
- `the_current_packer_writes_the_released_files`: this glyd's packer, on the same checkpoint, writes the same bytes as the release's. In the block layouts it is held to the
  directories of its own fit (below).
- `the_block_layouts_are_the_released_ones`: the codes and scales of every block pack here, laid out again by this glyd, are the bytes of its file.

| Directory | Written by | Format and layout |
|---|---|---|
| `v0.33.1-mma` | `glyd pack` of release 0.33.1 | glyd-v4, tiered, lossless |
| `v0.33.1-mma12` | the same | glyd-v3, 12-bit, lossless |
| `v0.33.1-a` | the same | glyd-v6, candidate A (three fraction bits), lossy |
| `v0.33.1-i6`, `-i5`, `-i4`, `-i3` | the same | glyd-v7, six, five, four and three-bit block codes (kestrel, linnet, wren; i3 has no level) |
| `main-i6`, `-i4` | this glyd | glyd-v7, the six and four-bit block codes with the codes and scales of the second fit (`"fit": 2` in a pack's entry) |
| `main-i6r`, `-i5r`, `-i4r` | this glyd (no release writes them yet) | glyd-v7, the block layout of the same bits, with o_proj and down_proj in the row layout (each row one input's weights) |
| `main-hb` | this glyd, from a synthetic Hummingbird export | glyd-v7 at the level hummingbird: two experts' matrices in codebook rows (c3r at three bits, c2r at two), a dense linear at i6 |
| `v1-0.27.0-mma` | glyd 0.27's packer (`glyd_gpu::v1`) | glyd-v1, the tiered layout of glyd 0.20 to 0.27 |
| `v2-0.27.0-mma` | glyd 0.27's packer | glyd-v2, a layer's experts each one pack in the same tiered layout, one held transposed |
| `v5-0.29.1-mma` | glyd 0.29.1's packer | glyd-v5, tiered and lossless, the embedding packed as a table |
| `main-penguin` | this glyd | glyd-v7 at penguin, as Gemma 4's penguin repos are saved |
| `main-i4x` | this glyd, from the tiny Qwen3 trained to four bits | glyd-v7, the exact four-bit layout (wren of a quantization-aware checkpoint) |

Each save's decoded tensors are held bit for bit to `glyd-engine/tests/packs/tensors.json`, and each that holds the tiny Qwen3 its logits on the CPU reference to
`glyd-engine/tests/packs/NAME.json.gz` (`glyd-engine packcheck`; `--gpu` with the GPU library's decode, in the GPU job). The formats the engine loads a downloaded
directory in are made from random models and held to `glyd-engine/tests/logits` (`packcheck --engine`, the GPU job): src/packcheck.rs.

The release's `glyd pack` wrote the checkpoint's path into each `glyd.json` (`source.repo`); it is `tiny-qwen3` here (nothing reads it).

A block layout says where codes and scales lie, not which ones: those are the packer's choice, its fit, which a pack's entry in `glyd.json` names (`fit`; none is 1, release 0.43's and before, and still
the five and three-bit layouts').
A better fit is no new format: every glyd that reads the layout reads its packs. It is a new number (`pack::fit_of`) and new fixtures beside the old ones, which stay as they are.

A change to a layout's bytes is a new format version with a new fixture; it must not edit these. To add a release's (the one that introduces a layout):
build its `glyd` and `glyd-gpu`, run `GLYD_PACK_SRC=DIR cargo test -p glyd-gpu write_pack_sources -- --ignored` (it writes the tiny checkpoint to `DIR/src`),
`glyd pack DIR/src tests/data/packs/vX.Y.Z-LAYOUT --layout LAYOUT` for each layout, and add the layout to `LAYOUTS` in `pack_compat.rs` if it is new.

The GPU job (`gpu-tests.yml`, on the GPU runner) also decodes every directory here with the GPU library: `glyd-gpu verify DIR --device cuda:0`.

The `main-*` ones are what this glyd writes today for layouts no release has: when a release writes one, replace the fixture with the release's (`glyd pack` of it) and keep the name `vX.Y.Z-LAYOUT`.

Not here: FP8 and FP4. They are not saved pack formats: an FP8 or NVFP4 checkpoint is read and packed in one of the layouts above (an FP8 source dequantised to bf16 first: `fp8_matrices_save_as_the_bf16_they_dequantise_to` in `save.rs`), and the engine's `f8` and `f8h` packs are made on the GPU when a model is loaded.
