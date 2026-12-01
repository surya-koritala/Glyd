- `glyd service` answers Ollama's `POST /api/show` for a model named by `name`, the field Ollama's earlier clients send, as `glyd serve` does: it was
  refused as a request that names no model. The answer is the named model's own server's (its capabilities, defaults and template), as it is for `model`.
