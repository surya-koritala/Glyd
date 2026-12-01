- A model whose chat template writes its tool calls in a markup no row of the table has still gets tool calls: the server renders the template with a
  call and without one and derives the row of its calls and its thinking from the difference. `/v1/glyd/info` says whose row reads the calls in
  `tool_calls.row` (`written` or `derived`, `info_version` 5).
- A template that takes tools but writes no call the server can read is refused with a sentence that says so, which `/v1/glyd/info` gives in
  `tool_calls.refused`; its `capabilities` (and `/api/show`'s) no longer list `tools`.
