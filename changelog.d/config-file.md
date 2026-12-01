- `glyd serve` and `glyd service` read one config file (TOML): a `[global]` section and a `[model."NAME"]` section for each model, with the context, the
  users, the level, the keep-alive, `pin`, the chat template's file and defaults, and the sampling defaults. It is `glyd/config.toml` in `$XDG_CONFIG_HOME`,
  else `~/.config` (on Windows `%APPDATA%`), or the file `--config FILE` or `GLYD_CONFIG` names. A key the file does not have stops the start and is named.
- Every flag of `glyd serve` and `glyd service` in the command table has an environment variable by one rule: `GLYD_` and the flag's name in capitals
  (`--keep-alive` is `GLYD_KEEP_ALIVE`). One order holds for every setting: the flag, then the environment, then the file, then the default.
- `glyd config show [serve | service] [MODEL]` prints the merged settings and where each came from (`--json` for a program); `glyd config path`, `glyd config
  schema` and `glyd config page` print the file's place, its JSON schema (`docs/config.schema.json`, marked unstable until 1.0) and its page (`docs/config.md`).
- `glyd completion bash | zsh | fish | powershell` prints a shell's completion script, made from the same table of commands and flags.
- New flags for the sampling a request gets where it names none: `--temperature` (`--temp` as before), `--top-p`, `--top-k`, `--min-p`,
  `--repetition-penalty`, `--presence-penalty`, `--frequency-penalty`.
- In `glyd service`, a model's section gives it a keep-alive of its own and `pin = true` keeps it loaded until `glyd stop` names it.
