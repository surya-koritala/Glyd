- Decoding is faster where a step has several rows of one conversation, as with guesses from a model's own draft head, from a draft model or from the prompt: the conversation's keys and values are read once for all of its rows. Models
  that keep them in 16 bits also decode faster for many users without guesses. Replies are the same to the last digit.
- The GPU library's `glyd_gpu_kv_decode_bf16` asks that the cache begin on a 16-byte line, as `glyd_gpu_kv_prefill_bf16` does (C API 27; a 4-byte line before). The engine refuses another start in words.
