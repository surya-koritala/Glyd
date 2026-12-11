- A conversation's KV blocks can be saved to a file and restored after a restart (llama.cpp's slot save, in this engine's forms): `glyd serve
  --kv-file-dir DIR`, then `POST /v1/glyd/kv/save {"name", "messages" | "prompt", "cache_salt"}` writes `DIR/NAME.glydkv` with the longest start of
  the conversation the server holds (its token ids and its blocks as the host tier of KV pages holds them), and `POST /v1/glyd/kv/restore {"name"}`
  puts them back in the host tier, so the next request that begins with them has them copied back instead of run again. A file of another model,
  revision or level is refused by name. The routes are the account's own (this computer's address and its secret in X-Glyd-Auth); a name cannot
  leave the directory; files are written owner-only and whole, and a link at a name is not followed.
