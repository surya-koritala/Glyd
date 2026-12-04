- The layer check's CPU reference of an attention rounds where each family's readers in bf16 and the engine round, for every family and not for
  Granite's dense layout alone. Nothing served changes: the engine's arithmetic is the same, and what moved is what its checks are held to. Until now
  the reference of nineteen builders was the f32 function, and that of four more held the rotary's cos and sin in f32, where transformers
  (`cos.to(dtype)`), vLLM and SGLang (their `cos_sin_cache` in the activations' type) and the engine's table hold bf16 values, and all of them hold
  the query, key and value products, the probabilities and the output in bf16. On small random models the difference stays inside the bound; on a
  release's own tensors it need not (Granite 4.2's did not), and a check that fails on rounding hides a real fault behind it.
  - From the f32 function to the readers' rounding points (`AttnRounding::FlashTable`): Llama's layout (Llama, Mistral, Qwen3 and the families read
    through it: Nanbeige, Alpamayo's text models, Cosmos3-Nano), Domyn Edge, Granite Swash, Mellum, Aion, LFM, MiMo, MiniMax, Flint, Cosmos3-Edge,
    Cohere's Command A+ and North, Kolibri, Beam, Ricursive, Dory, Ergo, Apertus, Unlimited OCR and Step.
  - From f32 cos and sin to bf16 ones, the rest as it was: the Qwen3.5 layout (Qwen3.5 to Qwen3.8, MiniCPM, Intern), Qwen4's experimental layout,
    AliceAI and Muse Glimmer.
  - As they were: Gemma 4 (transformers' eager attention, bf16 scores), Muse Spark (SDPA), Granite's dense layout (already so), and the families
    with no rotary (Inkling, the Nemotron-H layout), where the two are one function.
- On an RTX 4080 SUPER, the layer check on a release's own tensors with 800 real tokens and 4 steps, before and after, no bound changed:
  Qwen3-0.6B passes both ways, its worst attention block 1.66e-2 before and 1.30e-2 after against 2e-2 (24 of its 28 attention blocks nearer).
  Qwen3.5-0.8B's six attention blocks are within the bound both ways (worst 1.13e-2 before, 1.05e-2 after; three nearer, three farther), and its
  check fails both ways on another kind, which this change does not touch: one Gated DeltaNet block's decode steps, 4.04e-2 against 3e-2.
  The whole layer check on the small models passes (1,788 of 1,788 comparisons, the worst attention 1.26e-2 against 2e-2) and so does the whole
  logits check (81 comparisons, 77 held to a reference and 4 pinned, none past its bound).
- Recorded again, with no bound changed: the reference fixtures of 39 small models (every row moved; the bounds, notes and dates are the same), the
  13 saved-pack digests the tiny Qwen3 decoder is held to, the two hashes of the reference's rows that hold it to the same bits on every computer
  (the dense kind's and the Qwen3.5 layout's), and 49 of the 94 recorded descriptions (their kinds' digest alone: no plan and no weight map moved).
  Kolibri's small model is drawn from another seed of the 48 its draw is chosen from: under the readers' rounding the old draw's nearest router
  choice was 7.8e-3 from a tie, inside what the layer check leaves out as near one (1e-2); the new draw's is 1.71e-2. A test holds that no builder
  names an f32 attention, or f32 cos and sin beside a rotary.
