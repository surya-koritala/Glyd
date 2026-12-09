- Inkling and Inkling 2 serve a required or a named tool call (`tool_choice` `"required"` or a function), where they were refused: the call's markup
  (`<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`) is derived from the model's chat template, the prompt
  opens the call, and at the default strict level its grammar holds the call, as for the other families; a call the model makes of its own accord is
  held from its `<|content_invoke_tool_json|>` mark.
- The tool-call row of Qwen3, Qwen3.5 to Qwen4, Nemotron 3, LFM3-VL, MiniCPM-V, GLM-5.3 and DeepSeek-V4 and V4.1 is now the one derived from the
  model's chat template, mark for mark the row written for them before: `/v1/glyd/info` says `tool_calls.reader` `"derived"` and `row` `"derived"`
  for them (it said `hermes`, `xml`, `glm` or `dsml`). Their calls are read as before.
- Ergo's forced call opens its JSON as its template writes it, with no space after a colon or a comma.
