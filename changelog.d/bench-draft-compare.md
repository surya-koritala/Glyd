- `glyd-engine bench --draft-compare` measures each load with speculative decoding and with `--no-draft`, and keeps each load's decode speed both
  ways and the speedup (`draft_speedup` in the result). `--suite draft` holds a load that writes the prompt's text out again with a change (`edit`).
