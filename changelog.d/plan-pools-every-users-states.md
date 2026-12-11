- A server's plan holds every user's recurrent states beside one user's context in the KV pools, as the engine makes them. Models with
  states (Qwen4, the Qwen3.5 layout) served to several users were planned with one user's states, and a plan the GPU only just held was
  refused after the load: Qwen4 at wren on an L4 for 4 users at 4,096 tokens stopped after an 11-minute load, its pools 178 of a context's
  256 blocks. `serve` and `fit --users` now plan a shorter context where the users' states leave less room, or refuse before anything loads,
  saying the users (`... takes about 22.4 GiB of GPU memory for 8 users at 4096 tokens of context ...`).
- A server's context is cut to whole blocks of its KV pools (16 tokens, 64 where a model's indexer keeps an entry every 4 tokens): a context
  the room chose, such as 5,319 tokens, left the pools a block short of it and the engine refused the plan after the load.
