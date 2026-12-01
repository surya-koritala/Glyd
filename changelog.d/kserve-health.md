- KServe's v2 health and metadata: `GET /v2/health/live`, `GET /v2/health/ready` (400 while the model loads or the server drains, as the protocol has a false)
  and `GET /v2` (`{"name": "glyd", "version", "extensions": []}`), open as `/health` is, on `glyd serve` and `glyd service`.
- A 501 answer's status line says `Not Implemented` (it said `Internal Server Error`).
