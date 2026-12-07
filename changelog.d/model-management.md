- An unmodified Ollama client can pull and delete models through `glyd service`: start it with `--allow-pull --allow-unsigned-local`, then
  `OLLAMA_HOST=127.0.0.1:PORT ollama pull NAME` shows its progress bars and `ollama rm NAME` removes the model from Glyd's store. The
  flag lets only Ollama's own routes go without the account's secret, and only from this computer; from another computer the secret is
  still needed. It is off by default.
- A pull through the service first says what `glyd fit` says of the model on this computer: the level that will load, or why nothing
  does. The pull goes on either way.
- `ollama stop` and `ollama rm` unload the model on `glyd serve` and `glyd service` instead of running an empty generation.
