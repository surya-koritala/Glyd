- `glyd run MODEL --prompt "..."` answers on a model that thinks by default. Such a model (Granite 4.2 3B's template opens the thinking unless told
  not to) could think through the whole reply, and the command ended with "The model was still thinking when it ran out of room" and status 1. A
  prompt answered once now gives the thinking at most half of the reply's room (the reply is 2,048 tokens at most, or what the context has left):
  there the thinking is closed for the model, as the server's `--reasoning-budget` closes it, and the answer follows; a line says so. `run` reads
  `--reasoning-budget N` (that many tokens; 0: none; -1: no bound, as before) and `--max-tokens N` (the reply's most tokens), which it took and
  did not read. `--no-think` is as it was. The same bounds go with a prompt answered once through the service. A model whose thinking marks are
  not tokens of their own is not bounded, as on the server.
