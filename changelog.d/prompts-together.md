- Prompts that arrive together are read together. A server read a prompt of more than 64 tokens in a pass of its own, so the first tokens of 16
  requests sent at once came one pass apart; such prompts now share passes of up to 512 prompt tokens, the oldest first. On an RTX 4080 SUPER
  with 16 prompts of 100 tokens at once, the slowest first tokens (95th percentile) come at 147 ms where they came at 218 ms on Granite 4.2 3B, and
  at 82 ms where they came at 200 ms on Granite Swash 3B, the median at 95 for 115 ms and 59 for 107 ms, and all users' tokens a second are 3% and
  7% more. One request at a time is as it was: the same reply, the same speed, the same time to the first token of a 6,000-token prompt.
  - What it costs: with 4 prompts at once on Granite the median first token is 40 ms where it was 34 (the four now come together; the slowest
    at 46 ms where it was 54), and a user whose reply is being written while 8 prompts arrive waits up to 42 ms for one token where the wait was
    15 ms. `benchmarks/gpu/rtx4080s-prompts-together-2026-12-05` has every figure and the bounds that were tried.
  - Not changed: `GLYD_ENGINE_BATCH_PREFILL=0` (every reply the reply alone, bit for bit) still reads prompts one a pass, and so does a model
    whose sequences the server does not run in one pass.
