- Model variants: a name over a model that carries a system prompt, messages before the conversation, sampling defaults, and a Jinja chat template, a context and
  a number of users for its server, with no weights of its own. `glyd create NAME -f Modelfile` reads Ollama's Modelfile (`FROM`, `PARAMETER`, `SYSTEM`, `MESSAGE`,
  a Jinja `TEMPLATE`, `LICENSE`; a Go template, `ADAPTER` and a parameter Glyd has no field for are refused by name, with the line), `glyd cp` copies one or gives a
  model a second name, `glyd show` prints a variant's Modelfile, `glyd rm` takes one out, and `glyd ls` lists them.
- `glyd serve NAME` of a variant serves its base with its settings, and writes its defaults into each request that does not set them, through the OpenAI,
  Anthropic and Ollama APIs; `/api/show` says its Modelfile, its parameters, its system prompt and its base.
- `glyd service` serves variants over their base: two variants of one base load the base once (one that sets a context, users or a template has a server of its
  own). `/v1/models` and `/api/tags` list each variant, marked, with its base; the service now answers `GET /api/tags` itself. Its `/api/create` and `/api/copy`
  keep a variant over a downloaded model, with the account's secret, and name a field Glyd does not take in the refusal; `/api/delete` takes one out.
- `glyd serve` writes nothing in the model store: its `/api/create` and `/api/copy` answer 501 with where to make a variant, and its `/api/delete` removes nothing.
