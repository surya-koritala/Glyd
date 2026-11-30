- Every chat, completion and Responses reply of `glyd serve` has a `system_fingerprint` (`glyd-VERSION-HASH`), in each chunk of a stream too. It is
  the same across restarts with the same build, model, level and settings, and changes when the level, the chat template, the context or a
  sampling default does. `/v1/glyd/info` says it, and `glyd service` passes each model's through.
- `GET /version` answers the build's version with no key, on `glyd serve` and on `glyd service`.
