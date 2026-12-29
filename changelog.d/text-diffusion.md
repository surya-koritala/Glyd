- Text diffusion models: a block step beside the token step, for `glyd run` and `glyd serve`, with LLaDA2 as its first family (16-bit, one NVIDIA
  GPU). A block of tokens is written over several passes and streamed when it is settled. It has not been run on a GPU yet, and `glyd supports`
  does not list it. What a block step does not take (grammars, log-probabilities, penalties, draft models, the lossy levels and others) is
  refused by name (docs/serve-api.md, Text diffusion models).
