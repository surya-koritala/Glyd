- Speculative decoding by prompt lookup, with no extra weights: when one reply runs alone on a model with no draft model, the tokens that followed the
  last earlier occurrence of its last few tokens are drafted (up to 7 a round) and checked by the model in one pass. Greedy replies are the same tokens
  as without it; sampled replies keep the model's distribution. A model whose state cannot be gone back in (or whose experts are not all on the GPU,
  or that runs in stages) is not drafted, and `serve` and `run` say why when they start. `--no-draft` turns it off.
