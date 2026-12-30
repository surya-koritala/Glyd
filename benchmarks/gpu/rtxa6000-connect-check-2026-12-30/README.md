# `glyd connect TOOL --check` with a real model (#1685, 2026-12-30)

[check.txt](check.txt) is what the command said for each of the eight tools that `--write` writes for: codex, opencode, kilo, pi, qwen-code, goose, continue and hermes.

- **The server.** `glyd serve LiquidAI/LFM3-1.7B --context 65536` at penguin (lossless), on an RTX A6000 under Linux; `glyd` built from the branch of the release that has the command.
- **The steps.** `glyd connect TOOL --write`, then `glyd connect TOOL --check`, in a home folder with nothing of Glyd's in it. The first six tools against a server with a key
  (`GLYD_API_KEY`); continue and hermes, whose files `--write` does not make for a server with a key, against one without.
- **The answer.** Every line was `ok` for every tool, and the status 0. The tool call was asked three more times for codex, which is asked over the Responses API, and for pi, over Chat
  Completions: right each time.

Not run: the tools themselves after the check; another model; Windows and macOS; over TLS; the background service with a real model.
