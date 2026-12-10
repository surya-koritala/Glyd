- A streamed reply whose call stands with no `<tool_call>` around it (Cosmos3-Edge writes `<function=NAME>` alone) is read as a call, as it was when not
  streamed: it was sent as text with the finish reason `stop`. A streamed call that the reply ends without closing is closed, its arguments one JSON object.
- A forced call's text value ends where the reader ends it: a value the model ran on past `</parameter>` was read as a value and a second, empty call.
