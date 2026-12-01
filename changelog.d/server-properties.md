- `GET /v1/glyd/info` says how the model is served: the chat template's text and whether it is the model's own or Glyd's, whether the template takes
  tools, thinking and a system message, the capabilities, the modalities, the default sampling and output limit, the reader of the model's tool calls and
  the forms a reply can be held to. The answer carries `info_version` 2; `api` stays `glyd-serve/1`.
- `GET /props` answers the same in the shape llama.cpp's clients read (`default_generation_settings`, `chat_template`, `chat_template_caps`,
  `total_slots`), behind the API key.
- `/api/show` has the server's defaults in `parameters` and the chat template's text in `model_info` under `tokenizer.chat_template`; its
  `capabilities` are the list the info gives.
- Through `glyd service`, `GET /v1/glyd/info?model=NAME` and `GET /props?model=NAME` are the named model's.
