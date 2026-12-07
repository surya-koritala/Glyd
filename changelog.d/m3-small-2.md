- `glyd run` and `glyd serve` say in one line where a newer release is out, at most once a day: they ask where the repository's `releases/latest` sends, in two seconds at the
  most, and nothing is downloaded (`glyd update` moves to it). `GLYD_NO_UPDATE_CHECK=1`, or `update_check = false` in the config file's `[global]`, turns it off; it is never made
  with `--offline`, `GLYD_OFFLINE` or `HF_HUB_OFFLINE`, nor where `CI` is set, and nothing that goes wrong with it is said.
- `/v1/glyd/info` says what the chat template writes around a tool's answer and around a tool in the list of tools (`tool_calls.result_marks` and `tool_calls.list_marks`, each
  `{"open": ..., "close": ...}` or null; `info_version` 17). They are said, not used: a request is answered as it was.
- `glyd service` answers an error of Ollama's routes (`/api/show`, `/api/chat`, `/api/generate` and the rest under `/api/`: a model that fails to load, a name that is not
  downloaded, a missing key) as Ollama does, `{"error": "..."}`; it answered in OpenAI's shape, which an Ollama client does not read.
- `install.ps1 -Uninstall` (`& ([scriptblock]::Create((irm https://getglyd.com/install.ps1))) -Uninstall`, or `$env:GLYD_UNINSTALL = '1'` before `irm ... | iex`) takes out
  `glyd.exe`, `glyd-engine.exe`, the engine's licence and GPU libraries from the install folder, and the folder's entry on your user PATH; the models, the cache and the config
  file stay, and it says where they are. It has not been run on a Windows computer yet.
