- A GGUF file's sampling defaults are the model's, as a release's `generation_config.json`'s are. The keys `general.sampling.*` are what the file's
  converter wrote of the release's recommended sampling, and llama.cpp samples a request that names none with them; Glyd read none of them, so the
  same model answered a request with no temperature at 1.0 from its GGUF file and at the release's own from its safetensors. They are now read the
  way a release's are, and a request's own values and the operator's flags (`--temperature`, `--top-k`, `--repetition-penalty`, ...) still come
  first: `temp`, `top_k`, `top_p`, `min_p` and `penalty_repeat` as `temperature`, `top_k`, `top_p`, `min_p` and `repetition_penalty`;
  `penalty_last_n` as the tokens the penalties look back over (-1: all of them; a file that does not give it leaves the penalty over the whole
  context, as the release's `repetition_penalty` is, where llama.cpp looks back 64 tokens); `xtc_probability`, `xtc_threshold`, `mirostat`,
  `mirostat_tau`, `mirostat_eta`; and `sequence` as the samplers' order. `fit`, `run` and `serve` of a GGUF say which were taken in one line, and
  say in words each one that is not: a key of the group this engine has no sampler for, a value of another type, an order with a name that is no
  sampler here. A release's `generation_config.json` is read for `min_p` too.
  - LFM3-1.7B's 16-bit file gives a temperature of 0.1, a top-k of 50 and a repetition penalty of 1.1: served from the file, a request that names
    none is now sampled with them, as from the release. A directory made of a GGUF by an earlier version is made again (the reading's version is 2).
  - On an RTX 4080 SUPER, the release (LiquidAI/LFM3-1.7B, 2026-10-23) against its `LFM3-1.7B-BF16.gguf` at penguin, the record's eight prompts at
    temperature 0 and nothing else set: before, the same prompt ids and 0 of 8 replies the same (the release's penalty of 1.1 moved its greedy
    choice at the second or third token; the file's was not read), and of three prompts asked with no sampling field and one seed two gave other texts;
    after, 8 of 8 replies the same with every log-probability equal (451 of 451 places), and the seeded replies byte for byte the same.
    `fit` of the file says: "the file's sampling defaults are the model's here: top_k 50, temperature 0.1, repetition_penalty 1.1".
