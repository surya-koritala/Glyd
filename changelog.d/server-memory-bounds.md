- A JSON request body is bounded before any route parses it: at most 2,097,152 values (413 past it) and 128 levels deep (400). Its parsed form is counted
  in the client's share of bodies and in the server's 1 GiB whole until it is answered. Everything else a request holds that is counted (an embedding's
  answer, a platform's request) now counts in that whole too, not only in the address's share.
- A text longer than twice the context (at least 131,072 tokens) is refused after a count in pieces, not tokenized whole: one 14 MB prompt held about 4.3 GiB while
  it was tokenized.
- On Linux, memory freed after large requests is given back to the system within a few seconds of the server going idle. After eight requests of each of
  three large bodies at once, the process went from 11.4 GiB to 197 MiB.
