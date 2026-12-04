- An allocation the GPU has no memory for says its numbers: `cuMemAlloc of 5120 MiB (311 MiB of the GPU's 16376 MiB free): out of memory (2)`
  where every path said `cuMemAlloc: out of memory (2)`.
- The developer tools say in words what they were loading when the GPU runs out of memory, and what they put there: `kindcheck` (the whole model
  at the lossless level), `nhtoy` (every expert without `--expert-cache`) and `nhoffload` (every expert for the pass its cache runs are held to)
  ended in the bare CUDA line on Nemotron 3.5 Bolt's release (99.5 GiB lossless on a 16 GB card).
- `kindcheck CASE --dir MODEL --layers A..B` checks a range of a release's layers against the CPU reference, for a release that does not fit the
  GPU whole: a copy of the release cut to the layers A up to B (their tensors as stored, the embedding, the final norm and the head; config.json's
  lists of a layer each cut to the range) is written under the scratch directory, checked as a model of its own and deleted. The range's layers
  load whole at the lossless level, their experts too: the largest layer of Nemotron 3.5 Bolt (496 experts 2,560 wide) is 4.9 GiB as stored and
  fits a 16 GB card with the embedding and the head (2 GiB); a layer that does not fit the GPU alone is still out of reach (there is no check
  of a subset of a layer's experts). With `--sequence` the range's first layer reads the embedding of the tokens, not the output of the release's
  layers before it. A config that does not list its layers one by one takes a range from 0 only.
  Several ranges may be given in order (`--layers 7..8,84..88`): a family whose loader lays out a kind of layer needs one in the list (a
  Nemotron-H's attention), and a list without one is refused in words.
