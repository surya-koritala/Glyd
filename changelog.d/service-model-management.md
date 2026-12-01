- `glyd service` manages the models over HTTP: `POST /api/pull` (and `/v1/glyd/pull`) fetches a model from the Hub with its progress as Ollama's clients read
  it (the size and the disk's room said before a byte is fetched, then each file's `completed` of its `total`; a pull that was cut off goes on where it stopped),
  `DELETE /api/delete` (and `/v1/glyd/delete`) takes a model out of the store as `glyd rm` does (a model in use is not removed), and `POST /v1/glyd/load` loads one
  and answers when it is ready.
- `GET /v1/glyd/events` on the service streams every change: a model `loading`, `ready`, `load_failed`, `unloaded` (and why), `evicted`, and a pull's or a
  delete's progress.
- Each of these requests carries the account's secret (`X-Glyd-Auth`, as `glyd stop` sends it) and comes from this computer's own address unless the service is
  started with `--allow-remote-manage`; a pull over HTTP is off unless it is started with `--allow-pull` (`allow_pull = true` in the config file), and the refusal
  says how to turn it on. `glyd stop`'s unload, the pins and the shutdown are now refused from another computer too, unless `--allow-remote-manage` is given.
