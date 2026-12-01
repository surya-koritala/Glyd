- `stream_options.continuous_usage_stats` (vLLM's field), refused before, is read with `include_usage`: every chunk of a streamed chat or completion carries
  the usage so far (the prompt's tokens and the choice's tokens up to that chunk) in place of `"usage": null`. Without `include_usage` it does nothing, as in vLLM.
