- `glyd serve` of Qwen4 (`Qwen/Qwen4-35B-A3B`) at a lossy level starts: the plan counted the first block of the sparse attention's
  pooled keys (an entry every 4 tokens) at a token's bytes, and the server stopped after loading, its pools a block short of the context. On a
  16 GB card with the experts in the computer's memory it answered chats, tool calls and thinking requests at kestrel and wren (77.8 and 111.4
  tokens a second for one user).
