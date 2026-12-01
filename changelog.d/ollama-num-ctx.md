- Ollama's `num_ctx` is read per request: at most the server's context, the request is held to it (a chat too long for it loses its oldest turns, or is
  refused with `truncate: false`; the reply ends where that context does, or goes on with `shift`). The model is not loaded again: a `num_ctx` past the
  server's context has the server's, and the reply's last line says so in `num_ctx` (`asked`, `used`). Before, `num_ctx` was ignored.
