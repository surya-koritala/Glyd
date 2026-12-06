- Ibis's model runs through `glyd` like any other: `glyd run qwen3.8-flash-next`, `glyd serve qwen3.8-flash-next` and
  `glyd pull qwen3.8-flash-next` download its published packs (the weights outside the experts and one pack of experts) and load them at
  the hummingbird level. Its three modes are tags on the name: `:precise` (the one a name with no tag takes), `:best` and `:fast`;
  `:penguin` is still the release itself. A model and one of its sizes can be written as one word (`qwen3.8-flash-next` for
  `qwen3.8:flash-next`). An install made by Ibis's earlier scripts keeps its download: it is in the Hugging Face cache already.
- `glyd serve MODEL --page DIR` serves the chat page in `DIR` in place of the built-in one, with the computer's live numbers at
  `/v1/glyd/status`. Ibis's page (`--page ibis/tools`) renders tables, code and diagrams and runs the model's HTML in a sandboxed frame.
- `ibis/setup.sh`, `ibis/setup.ps1` and the scripts in `ibis/tools` call `glyd` (`glyd pull`, `glyd serve`, `glyd bench`) and install Glyd
  with its own installer. `GLYD_CTX`, `GLYD_USERS`, `GLYD_GPUS` and `GLYD_QWEN` still work and print what each is now.
  `tools/bench.sh` writes `bench-report.json` (it wrote `bench-report.md`). Two cards (`GLYD_GPUS=0,1`) and the MCP server still use the
  model's earlier programs inside `glyd-engine` (`qwenserve`, `qwenmcp`), which are superseded and stay until those two have moved.
