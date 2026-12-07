- When another program takes GPU memory while a model is served, generation goes on: what serving uses is made at load, and a step that still
  finds no memory sends its requests back to wait and run again (slower, never a crash, no request dropped). A request held back for 30 seconds
  gets 503 with `Retry-After: 5`. `glyd ps`, `/v1/glyd/info` (`memory.pressure`) and `/v1/glyd/status` say how much memory was taken and since when.
