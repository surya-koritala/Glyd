- `--max-body-bytes N` (TGI's `--payload-limit` is the same flag) sets the most bytes a request's body may be, as it comes and once inflated: 16 MiB
  where it is not set, as before; past it 413. `/v1/glyd/info`'s `limits.max_body_bytes` says it, and `glyd service` passes it to each model.
