- A Nemotron-H reply no longer changes in its last bits with the number of requests beside it, up to 16 at once: each expert's sum is always added in one order. Before, the order followed how many requests shared the step, and at a near tie another
  token could be picked. A prompt's bits, and those of a step of many requests, are the ones they were.
- With `--exact-replies` or `GLYD_ENGINE_BATCH_PREFILL=0`, a mixture-of-experts model whose experts are all in one GPU's memory writes up to 16 replies in one step in place of one a step, each still the reply the request gets alone. The hummingbird
  level, experts in the expert cache, experts across GPUs, and Kimi-K3 and ERNIE 5.5 (their experts work in a latent space) stay at one a step.
