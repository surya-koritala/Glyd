- `glyd fit` no longer underpredicts penguin's speed on an RTX 4080 SUPER and the cards of its class. It said 94 tokens a second (85 to 104) for
  granite-4.2-3b at penguin where the run made 121 to 126. No calibration record was of a lossless level, so the share of the memory rate that the
  lossless layout's weights are read at was a default, 0.72 of the packs', on every GPU class; measured, it is the packs' own share on this card. The
  class's records now hold that release's two penguin runs (997 and 6,811 prompt tokens, one user), and `fit` says 122 (110 to 135); a check of the
  plan against the machine has penguin at 122.1 predicted and 122.7 made, 109.3 and 109.6 at 6,811 tokens, and the three lossy levels within 1.8%.
- A run's speed kept on a machine refines later predictions there only where it was measured against the same figures: each kept run names the
  figures it was held to, and one kept by a build with other figures is not counted. Without this the corrected prediction was multiplied by how far
  the old one had been off (on the same card `fit` said 158 tokens a second from runs an earlier build had kept).
- Not changed: prompt speed on this shape is underpredicted (9,061 tokens a second said, 11,036 to 11,307 made at 997 tokens and 9,942 to 10,067 at
  6,811). The three prompt figures cannot hold this shape and gemma-4-12B's at once, so its prompt rates are not among the records.
