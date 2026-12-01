- The operator controls what an image in a request may fetch: `--allowed-media-domains` (vLLM's: only these hosts, each redirect's too),
  `--media-allow-private-urls` (llama.cpp's: hosts on this computer or its network, never fetched otherwise), `--image-fetch-timeout` and
  `--max-image-fetch-size` (30 s and 64 MiB unless set), and `--limit-mm-per-prompt '{"image": N}'` (vLLM's; 16 a prompt unless set, refused past it in
  vLLM's words). Each has its `GLYD_` variable and config key, and `glyd service` passes them to each model.
