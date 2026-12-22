- A server that nobody asks can give its GPU memory back and stay up. `glyd serve MODEL --sleep-idle-seconds 600` sleeps after ten idle minutes, and the next request finds
  the model there again: level 2 (the default) takes the whole model off the GPU and holds its compressed files in the computer's memory, level 1 (`--sleep-level 1`) gives
  the KV cache back alone. Conversations that were kept go on after the wake. `POST /v1/glyd/sleep` and `/v1/glyd/wake` do it on demand, and so do vLLM's (`/sleep`, `/wake_up`,
  `/is_sleeping`) and SGLang's (`/release_memory_occupation`, `/resume_memory_occupation`) paths, each request with the proof of the server's secret that its other management
  requests take. (#451)
