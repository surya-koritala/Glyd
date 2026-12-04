- `glyd fit` says what the server will do with the experts the GPU does not hold. Where the computer's memory holds the experts and not the
  copies the CPU would compute them from, the server copies each missed expert to the GPU as it is read; `fit` said `the CPU computes the rest`
  of every such plan and gave the computing host's speed. It now takes the server's own decision for the machine it plans (one function, read by
  both) and says `the rest copied to the GPU as they are read`, with no speed until the level has run there (`no estimate`, and why; `--json`:
  `tokens_per_second` null and `"misses": "copied"`), as for a model whose step it has no figure for. On an RTX 4080 SUPER, Nemotron 3.5 Bolt
  was predicted ~60 and ~55 tokens a second at wren and linnet and made 21 to 40. Once a level has run on the machine, `fit` gives what it
  measured, as before.
- The share of expert reads a cache serves is given as the range two records of a release's own reads measured (`about 54% to 59% of expert
  reads`) where the misses are copied, in place of one figure that said more than both (61% where 56% to 58% were measured).
- The ladder's step to experts in the computer's memory says `slower, by how much is not estimated until it has run here` where they are copied,
  in place of a percentage from the computing host's figures (`cost_percent` null in `--json`).
- After such a level has loaded, `fit` no longer gives the speed of the made-up prompt the engine times after a first load as "measured": for a
  plan whose misses are copied that prompt is not timed (on an RTX 4080 SUPER it ran at 63.5 tokens a second after Nemotron 3.5 Bolt's wren
  loaded, where the record's prompts made 24 to 40, and `fit` then said `~63 tokens/s ... measured: 1 replies`). `fit` says `no estimate` until a
  reply of `glyd run` at that level has been timed there; a server's replies are not kept with the plan yet.
