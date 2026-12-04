- `glyd serve` and `glyd service` take the chat template's settings at the start: `--chat-template FILE` serves a Jinja file in place of the model's own
  template, or gives a model that ships none its template (a file that does not parse stops the start with its line named); `--chat-template-kwargs JSON`
  sets default template arguments, which a request's `chat_template_kwargs` override key by key (`--no-think` is the argument `enable_thinking: false`);
  `--reasoning-effort-map JSON` says what the template is given for each `reasoning_effort`, another effort or template arguments.
- `GET /v1/glyd/info` says whether the chat template is the model's, Glyd's or the operator's (`chat_template.source`) and lists the operator's defaults
  (`defaults.chat_template_kwargs`, `defaults.reasoning_effort_map`), from `info_version` 3. The `system_fingerprint` changes when one of these defaults does.
