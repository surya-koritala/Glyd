- SGLang's `POST /parse_function_call` and `POST /separate_reasoning` run the served model's own readers on a text a client gives: the tool calls (each
  call's `tool_index`, `name` and `parameters`, and the `normal_text` they leave) and the thinking split from the answer (`reasoning_text`, `text`, and the
  blocks with `return_blocks`), read as the server reads the model's replies. Behind the key; through `glyd service` the body names its `model`.
