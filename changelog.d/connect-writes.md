- `glyd connect` has the lines for Codex CLI, Qwen Code, Kilo Code, Cline, Goose, Pi, Hermes Agent and aider. `glyd connect TOOL --write` puts them into the
  tool's own file: it shows what changes, leaves your other settings and your default model as they are, keeps the file as it was beside it, and writes no key.
- `/v1/responses` takes functions in a `namespace`, as Codex CLI sends its own: a call of one comes back with its name and its namespace.
