- Inkling and Inkling 2: a reply's blocks are read. The family writes a turn as blocks under `<|message_model|>`, each closed by `<|end_message|>`: the
  thinking after `<|content_thinking|>`, the answer after `<|content_text|>`, a tool call as
  `NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}`. Before, the chat API returned that markup as the reply's text, with no reasoning
  split and no tool calls. Now the thinking is `reasoning_content`, the answer is `content`, and each call is a `tool_calls` entry with its arguments
  as the model wrote them, whole and streamed (`/v1/glyd/info`'s `tool_calls.reader` says `inkling`).
- A reply held to a grammar (`response_format`, a JSON schema) begins in a text block the prompt opens, and does not think first.
- `tool_choice: "required"` and a named function are refused in words for this family for now: it writes a call's name before the call's block,
  which a forced call's opening does not write yet. `tool_choice: "auto"` is served.
