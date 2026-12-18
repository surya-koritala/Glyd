- A JSON request body is bounded before any route parses it: at most 2,097,152 values (413 past it) and 128 levels deep (400). Its parsed form is counted
  in the client's share of bodies and in the server's 1 GiB whole until it is answered. Everything else a request holds that is counted (an embedding's
  answer, a platform's request) now counts in that whole too, not only in the address's share.
- A text longer than twice the context (at least 131,072 tokens), or four bytes a token of that, is refused (400) and not tokenized whole: one 14 MB prompt
  held about 4.3 GiB while it was tokenized. A request that asks for truncation (`truncate_prompt_tokens`, an embedding's `truncate`) is still served: only
  the side it keeps is tokenized, and the tokens kept are the ones main kept. A text whose bound's worth of bytes holds fewer tokens than are kept is cut by
  bytes first, and its count of dropped tokens is estimated.
- Behaviour change: requests main served that are now refused. A body of more than 2,097,152 JSON values, for example a prompt of 3 million token ids or an
  object of 1.2 million duplicate keys, is refused with 413. A text past the tokenizing bound that does not ask for truncation is refused with 400.
- On Linux, memory freed after large requests is given back to the system within a few seconds of the server going idle. After eight requests of each of
  three large bodies at once, the process went from 11.4 GiB to 197 MiB.
