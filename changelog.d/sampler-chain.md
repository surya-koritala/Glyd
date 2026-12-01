- The samplers llama.cpp's clients ask for, by llama.cpp's request fields: DRY (`dry_multiplier`, `dry_base`, `dry_allowed_length`, `dry_penalty_last_n`,
  `dry_sequence_breakers`), XTC (`xtc_probability`, `xtc_threshold`), locally typical (`typical_p`), top-n-sigma (`top_n_sigma`), Mirostat 1 and 2 (`mirostat`,
  `mirostat_tau`, `mirostat_eta`) and `repeat_last_n` for the penalties. Ollama's `options` of the same names reach them.
- A request's `samplers` sets the order the samplers run in (names, or llama.cpp's letters); `--samplers LIST` (`samplers` in the config file, `GLYD_SAMPLERS`)
  sets the server's. The default is today's order, so a request that names none of the new fields draws the same tokens as before, seed for seed, and greedy
  decoding is unchanged. `/v1/glyd/info` says the order in `defaults.samplers` (`info_version` 4), `/props` in `params.samplers`.
- A draw with one of the new samplers, or another order, is made on the host from the row of logits; the others are drawn on the GPU as before.
