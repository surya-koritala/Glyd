- A tool call or a thinking whose marks are special tokens of the model's tokenizer is read by the marks' ids, as vLLM's token-id terminals are: such a call is
  held by its grammar (the grammar writes the mark as its token, and the calls' grammar starts at the opening mark's token), where before it went without one.
  The same characters written as text are no mark (a reply that writes `<tool_call>` in its answer is that answer, not a call), and a thinking whose closing
  mark is a special token is split from the answer with `skip_special_tokens` on. `/v1/glyd/info` lists the marks found by their ids in `tool_calls.by_id`
  (`info_version` 8). The families whose marks are text are read as before.
