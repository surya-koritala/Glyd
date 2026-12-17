- On a Mac, the Apple GPU backend can now hold part of a model: a range of its layers (the first stage embeds the tokens, a middle stage
  takes the hidden rows of the stage before, the last runs the final norm and the head), with the weights and keys and values of its own
  layers alone, at the release's own weights and at a save's levels. Stages hand each other one bf16 tensor of hidden rows a step; a
  model cut into stages gives the whole model's greedy tokens (its logits differ from the whole model's by the boundary's rounding to
  bf16). This is the groundwork for a Mac taking part in `glyd cluster`; nothing a user runs changes yet.
