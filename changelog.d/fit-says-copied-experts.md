- `glyd fit` says what the server will do with the experts the GPU does not hold. Where the computer's memory holds the experts and not the
  copies the CPU would compute them from, the server copies each missed expert to the GPU as it is read; `fit` said `the CPU computes the rest`
  of every such plan and gave the computing host's speed. It now takes the server's own decision for the machine it plans (one function, read by
  both) and says `the rest copied to the GPU as they are read`, with no speed until the level has run there (`no estimate`, and why; `--json`:
  `tokens_per_second` null and `"misses": "copied"`), as for a model whose step it has no figure for. On an RTX 4080 SUPER, Nemotron 3.5 Bolt
  was predicted ~60 and ~55 tokens a second at wren and linnet and made 21 to 40. Once a level has run on the machine, `fit` gives what it
  measured, as before.
- The share of expert reads a cache serves is given as the range two records of a release's own reads measured (`about 54% to 57% of expert
  reads`) where the misses are copied, in place of one figure that said more than both (61% where 56% was measured).
- The ladder's step to experts in the computer's memory says `slower, by how much is not estimated until it has run here` where they are copied,
  in place of a percentage from the computing host's figures (`cost_percent` null in `--json`).
