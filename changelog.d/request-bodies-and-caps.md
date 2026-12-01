- A request body may come compressed (`Content-Encoding: gzip` or `deflate`, or SGLang's `x-body-compressed`): it is read as the body it inflates to, and
  refused (413) where it would inflate past 16 MiB; another coding is 415.
- A JSON request that gives a Content-Type other than JSON's is refused in vLLM's words; one that gives none, or the form type `curl -d` sends by default, is read as before. Ollama's API takes any.
- A request names at most 64 stop strings and 128 stop tokens, and a request for a prompt's tokens or their text takes at most twice the context (at least
  131,072 tokens): past them it is refused in words.
