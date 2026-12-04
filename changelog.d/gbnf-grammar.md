- A reply can be held to a grammar in GBNF, llama.cpp's form: the `grammar` field on the chat and completions endpoints. The server reads it into the grammar
  engine it has (llguidance) a character at a time, as llama.cpp reads it; a GBNF text that does not read is refused, 400, with its line, and token references
  (`<...>`) are refused by name, and so is a grammar whose groups are nested more than 64 deep. vLLM's `guided_grammar` and `structured_outputs.grammar` written in GBNF (`root ::= ...`) are read as GBNF too.
- `/v1/glyd/info` lists `gbnf` among `reply_forms`.
