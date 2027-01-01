# The background service

`glyd service` keeps one program running that owns the API port, loads a model when a request names it, unloads it after it has been idle, and holds more
than one model at a time. After `install.sh` on Linux with an NVIDIA GPU it is a user unit of your account: it answers on `127.0.0.1:11434` from then on and at
every login, with no command typed (`GLYD_NO_SERVICE=1` in front of `sh` leaves it out; `glyd service uninstall` takes it out).

```
glyd pull granite4.2:3b                        # download a model (by name or Hub id)
curl localhost:11434/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"granite4.2:3b","messages":[{"role":"user","content":"hi"}]}'    # loads it; the answer streams as with glyd serve
glyd ps                              # what is loaded, for how long, and when it is unloaded (or that it is pinned)
glyd service pin granite4.2:3b                 # keep it loaded once it is loaded (glyd service unpin to let it go)
glyd stop granite4.2:3b                        # unload it now (glyd stop --all)
glyd run granite4.2:3b                         # a chat through the service (its model, no second copy on the GPU)
glyd service install | uninstall | status | start | stop | restart
glyd service login off                         # do not start it at login (login on: start it; login alone says which)
glyd tray                                      # an icon in the menu bar or the system tray for all of this
```

`http://127.0.0.1:11434/chat` is a chat page over every model that is downloaded: the one chosen there is loaded as its first message is sent
(`?model=NAME` in the address chooses one). [The icon in the menu bar](tray.md) opens it.

The service is a supervisor: each model is a `glyd serve` of its own on a loopback port, so a model has the server's behaviour as it is (constrained decoding, tools, the
kept KV cache) and leaves the GPU by its program ending, which frees all of its memory. The service passes the request through and streams the answer back.
It has the same models by their names, whatever folder it was started in. It needs a home folder for its own files, or `XDG_STATE_HOME` set to a whole path.

| | |
|---|---|
| `--port N` | The port. Fixed (11434, where Ollama's clients also look). A port in use is an error that names the program that has it, never a move to another port. `glyd ps`, `stop` and `run` read `--port N` or `GLYD_SERVICE_PORT=N`. |
| `--keep-alive T` | How long a model stays loaded after its last request: `90s`, `5m` (the default), `2h`, `0` (unload at once), `never`. A model's section of the config file, and a request's `keep_alive`, go over it for that model (below). |
| `--max-loaded N` | The most models held at once. Where the GPU's memory can be read (nvidia-smi) models are held by memory: a load first unloads the least recently used idle models until the model's footprint fits beside what is free, and this is only a ceiling (16). Before a model's first load its footprint is what its plan says (`glyd fit` run for it with the model's flags, planned for the memory the idle models would leave, as llama.cpp's router measures a model in a short-lived child); after it, what the load took, measured again once its first request is done. After an unload the load waits, 10 s at most, until the driver says the memory is free. Where it cannot (a Mac, AMD), it is the count (2). A request for a model when every loaded one is busy waits up to 30 s (`--waiting-timeout` where it is given), then is answered 503 with `Retry-After: 1`; a load that fails for want of memory is tried again once with the idle models unloaded, then at half the context, down to 4,096 tokens (`glyd ps` says `context reduced from 32768 to 16384 tokens`, the status JSON `context_reduced`). |
| `--models-memory-margin N` | The MiB of the GPU's memory a load leaves free beside its model (768 where not set; llama.cpp's router's flag): idle models are unloaded, the least recently used first, until a model's footprint fits with it. |
| `--stop-timeout SECS` | How long a model's program is given to end on its own when it is unloaded (it drains its requests on SIGTERM) before it is killed (llama.cpp's router's `stop-timeout`); 0, the default, kills it at once, as before. On Windows it is killed at once. |
| `--no-models-autoload` | A request does not load its model (llama.cpp's router's flag): one for a model that is not loaded, nor being loaded, is refused 400 `model is not loaded`, unless its query says `?autoload=true` (or `1`); `?autoload=false` keeps a request from loading its model where the service loads on request. `POST /v1/glyd/load` (`glyd run`, a pin) loads as before. |
| `--max-queue N` | The most requests that wait for their model, to be loaded or for room (Ollama's `OLLAMA_MAX_QUEUE`): the next one that would wait is answered 503 at once, `server busy, please try again.  maximum pending requests exceeded`, in Ollama's words. A request for a model that is loaded does not wait and is served. None where not set (Ollama's is 512). |
| `--busy-timeout SECS` | A model whose oldest request in flight has run this long is ended (LocalAI's watchdog's busy timeout): its requests' answers are cut, its memory is free, and the next request loads it again (the `unloaded` event says `reason: busy`). Checked every half second; 0, the default, never. |
| `--watchdog-timeout SECS` | A model's server whose scheduler step runs this long ends (exit 5), and the next request for the model loads it again (SGLang's step watchdog; [its page](serve-api.md), Operations). 300 s, or twenty times the plan's predicted step where that is longer, when not given; 0: off. Passed to each model's `glyd serve`; a model's section of the config file may set its own. `--busy-timeout` bounds a request; this bounds one step of the engine. |
| `--context N`, `--users N`, `--temperature X` and the other sampling defaults | Passed to each model's `glyd serve`. |
| `--max-num-active-seqs N`, `--long-prefill-token-threshold N`, `--prefill-schedule-interval N`, `--batch-wait-timeout-ms N` | The scheduler's settings, passed to each model's `glyd serve` ([its page](serve-api.md), The scheduler). |
| `--stream-interval N`, `--enable-force-include-usage`, `--sse-keep-alive-interval SECS`, `--fingerprint-mode MODE`, `--fingerprint-value TEXT` | vLLM's streaming and fingerprint flags, passed to each model's `glyd serve` ([its page](serve-api.md) says what each does). |
| `--max-in-flight N`, `--max-concurrent-requests N`, `--max-queued-requests N`, `--max-queued-tokens N`, `--waiting-timeout SECS`, `--running-timeout SECS`, `--max-body-bytes N` | The bounds of a model's requests, passed to each model's `glyd serve` (a model's section of the config file may set its own): a request past one is answered by the model's server, 413, 429 or 503 in the words [its page](serve-api.md) gives (Limits), and the service passes that answer on. None is set by default but the 8,192 requests in flight and the body's 16 MiB. The service reads a body of up to 128 MiB itself before it passes it on. `--waiting-timeout SECS` is also how long the service holds a request that waits for a place among its loaded models, every one in use (30 seconds where it is not given; 0: no bound), then answers 503 with `Retry-After: 1`. The model servers' further bounds and orders (`--first-token-target`, `--kv-free-floor`, `--wait-cap`, `--admission-order`, `--key-policy` and the rest: [their page](serve-api.md), The scheduler and Limits) are passed on the same way. |
| `--config FILE` | The config file, in place of the default one (below); `none` reads no file. |
| `--chat-template FILE`, `--chat-template-kwargs JSON`, `--no-think`, `--reasoning-effort-map JSON`, `--reasoning-budget N`, `--reasoning-budget-message TEXT` | The chat template's file and defaults and the default budget of a reply's thinking, passed to each model's `glyd serve` ([its page](serve-api.md) says what each does). A template file that does not parse stops the service's start, with its line. `GET /v1/glyd/info?model=NAME` says what a model is served with. |
| `--host H` | An address of your choice. One that is not this computer's own needs `GLYD_API_KEY` or `--insecure-no-auth` (else the service does not start), and gives the warning `glyd serve` gives. `--allowed-origins` and `--allowed-hosts` as for `glyd serve`. |
| `--tls-cert FILE`, `--tls-key FILE`, `--tls-client-ca FILE`, `--tls-client-auth MODE` | HTTPS on the service's port, client certificates checked against an authority, and a renewed certificate loaded on SIGHUP or when the files change, as `glyd serve` has them ([its page](serve-api.md), TLS on the listener). With TLS on, plain HTTP is still taken from this computer's own address (127.0.0.1, ::1), for `glyd ps`, `stop`, `pin` and `run`, except where client certificates are required (`--tls-client-auth required`, the default with `--tls-client-ca`): there every connection shows one, so this computer's commands do not reach the service (stop it with its unit or SIGTERM). A plain request from another address is answered 400 with the address to use. The models' own servers listen on loopback without TLS. |
| `--allow-pull` | A request that carries the account's secret may pull a model from the Hub (below). Off by default. A download that you say yes to on Glyd Code's screen does not need it. |
| `--allow-remote-manage` | A request that pulls, deletes, loads or unloads a model, pins one or stops the service may come from another computer (it still carries the secret). Off by default. |
| `--allow-unsigned-local` | An unmodified Ollama client on this computer (`ollama pull`, `ollama rm`, `ollama create`, `ollama cp`) may manage the models without the secret (below). Off by default. |

## The config file

The service reads [the config file](config.md) at its start (`glyd/config.toml` in `$XDG_CONFIG_HOME`, else `~/.config`; on Windows `%APPDATA%`; `--config FILE` or
`GLYD_CONFIG` names another): `[global]` holds the flags above under their names with `_` for `-`, and each model has a section of its own, by the name a request asks
for it under.

```toml
[global]
keep_alive = "10m"
max_loaded = 2
default_model = "granite4.2:3b"   # the model of a request that names none

[model."granite4.2:3b"]
level = "wren"            # a request for granite4.2:3b is served at wren
context = 16384
keep_alive = "1h"         # this model's own, over the service's
pin = true                # kept once loaded: not unloaded when idle, nor to make room (glyd stop still unloads it)
load_on_startup = true    # loaded when the service starts, not at the first request (llama.cpp's preset key)
chat_template_kwargs = { enable_thinking = false }
```

Each model's `glyd serve` is started with its section over `[global]`, with the settings that `[global]` alone has too (`host_margin`, `host_memory`, `access_log`,
`max_body_bytes_per_address`; only `grpc_port`, a port of one server, is for a `glyd serve` of your own); a flag of the service, or its environment variable (`GLYD_` and the flag's name:
`GLYD_KEEP_ALIVE=10m`, `GLYD_CONTEXT=8192`), goes over the file for every model. A key the file does not have stops the start, named; so does a model's section that its server would refuse (a chat template file that does not parse, with its line; a keep-alive that is no time). `glyd config show service`
prints what the service would start with and where each value came from; `glyd config show serve NAME` the same for one model. `glyd service install` writes a
`--config FILE` given to it into the unit with its whole path; the default file needs nothing. `glyd ps`, `stop` and `run` find a service whose port the file sets.

`glyd config set KEY VALUE` changes one key of `[global]` and leaves the file's other lines as they are (`glyd config unset KEY` takes one out); `glyd service restart`
starts the service again with it. A request that names no model is refused, unless `default_model` names the one it gets; `/v1/models` marks that one
`"default": true`.

## Each model's keep-alive, loading and pins

A request sets how long its model stays loaded when it is idle, from that request on: Ollama's `keep_alive`, in the body of any request that names a model
(`/api/chat`, `/api/generate` and the `/v1` ones alike). A time as a string (`"10m"`, `"1h30m"`, `"90s"`), a number of seconds, `0` (unloaded as the request
ends), or a negative number or `"-1"` (no end). A request with none gives the model its own again: its section's `keep_alive` in the config file, else the
service's `--keep-alive`. So two models told different times unload at their own times. What is not a time is refused (400).

```
curl localhost:11434/api/chat -d '{"model":"granite4.2:3b","messages":[]}'                      # loads the model, runs nothing
curl localhost:11434/api/chat -d '{"model":"granite4.2:3b","messages":[],"keep_alive":-1}'      # loads it, kept until told otherwise
curl localhost:11434/api/chat -d '{"model":"granite4.2:3b","messages":[],"keep_alive":0}'       # unloads it now (not loaded for that)
```

A chat with no messages, or a generate with no prompt, loads its model through the service and runs nothing (`done_reason` `load`); with `keep_alive: 0` it
unloads the model at once, or as its last request ends where one is running, and loads nothing (`done_reason` `unload`). The service passes Ollama's `/api`
requests that name a model to that model's server as it passes `/v1`'s, and answers `GET /api/ps` itself: each loaded model with its own `expires_at` (when it
is unloaded if no request comes; for a pinned model, or one with no end, the far date Ollama writes for no end), `size_vram` where its memory was measured, and
`pinned`.

A pinned model is kept once it is loaded: it is never unloaded when idle, nor to make room for another (the least recently used model that is not pinned goes
instead), nor by a request's `keep_alive: 0`. `glyd stop` still unloads it. Pins come from the config file (`pin = true` in a model's section) and, while the
service runs, from `glyd service pin MODEL` and `glyd service unpin MODEL`, which carry this account's secret as `glyd stop` does (`POST /v1/glyd/pin` with
`{"model": NAME, "pin": true}`; a pin set so lasts until the service stops). An unpinned model goes by its keep-alive again.

A model whose section says `load_on_startup = true` (llama.cpp's preset key) is loaded when the service starts, one after another in the file's order,
before any request names it (`loading` and `ready` events as for any load; a load that fails is said on the service's standard error). It is then a model
like the others: unloaded when idle by its keep-alive unless it is pinned too.

### Models that an agent works on

`glyd code` works on this service where it runs, and so do the tools that you connected with `glyd connect` or on Glyd Code's screen. Their models are loaded with a chat length for an
agent: up to 65,536 tokens, the longest that fits. A chat length that you set yourself (`context`) stays as you set it, and a model that no agent works on is loaded as before. A
model that is loaded with less already is loaded again when an agent asks for it, but not while it answers somebody.

While a window of Glyd Code is open, the models it works on are not unloaded for being idle; a request's `keep_alive: 0` does not unload them either. Another model that needs their
room still gets it, as always. When the last window closes, their keep-alive begins; the service and the models of other programs are not touched.

`glyd ps` shows when each model unloads, `pinned`, or `never`; `/v1/glyd/service` has for each model `keep_alive_secs` (null: no end), `unload_in_secs`,
`expires_at` and `pinned`.

## Models that sleep

With `--sleep-memory GIB` (off by default) a model that is unloaded because it was idle sleeps: its server ends and the GPU is free, as before, and
its weight files stay in the computer's memory, within that budget. The next request for it starts its server again, which reads those files from
memory and not from the disk. Where the budget is full, the model that has slept longest gives way; a model larger than the budget does not sleep.

`/v1/models` says `sleeping` for such a model, `/v1/glyd/service` lists what sleeps (`sleeping`: each model's bytes, how long it has slept, and
whether its files are locked in memory or only kept as the system's file cache keeps them, where the account may not lock that much), and the
`ready` event of the load that wakes it says how long it slept. A model that is stopped by name, deleted, or unloaded to make room for another does
not sleep. Linux and macOS; on Windows the flag holds nothing.
A load whose plan keeps weights in the computer's memory (experts or dense layers beside the GPU) and does not find that memory free, with
2 GiB to spare, lets the sleeping models go first, the longest asleep first (event `woken`, reason `host_memory`): sleeping never holds memory
a load needs. `glyd service sleep MODEL` puts a loaded model to sleep now, without waiting for it to be idle for its keep-alive (refused in words where it is
pinned, in use, not loaded, or the service has no `--sleep-memory`), and `glyd service wake MODEL` loads it again and says how long that took;
both carry this account's secret (`POST /v1/glyd/sleep` and `/v1/glyd/wake` with `{"model": NAME}`). The service's `/metrics` has the models asleep (`glyd_service_models_sleeping`), the memory that holds them (`glyd_service_sleep_bytes`, of
`glyd_service_sleep_memory_bytes`), and the loads of models that slept: how many and their seconds (`glyd_service_wake_seconds_count` and `_sum`)
and the last one's (`glyd_service_last_wake_seconds`). `glyd ps` lists what sleeps under the loaded models, and says how long the last wake took.

## Replicas of a model

A model whose section says `replicas = N` (2 to 16) is served by N servers of it, each a `glyd serve` of its own, so a computer with several GPUs
serves N times the requests of one:

```toml
[model."qwen3.8:27b"]
replicas = 4            # one server on each of GPUs 0, 1, 2 and 3
# devices = "0,1,2,3,4,5,6,7"   # or the GPUs to share out in order: here two for each replica
```

Each replica has its own GPUs: where the section's `devices` lists as many GPUs as replicas, or a multiple of it, each takes its share of the list in
order; with no `devices`, replica 1 has GPU 0, replica 2 GPU 1, and so on. A request goes to a replica that is idle; where the loaded ones are all busy
it loads the next; and once all are loaded it goes to the one of the lowest load, equal ones taking turns. A replica's load is the requests in
flight to it, or the sequences it says it runs and holds waiting where that is more, with its waiting ones weighed again where its KV cache is more
than half full (the rule of vLLM's replica front end); each replica is asked its load at most four times a second. A replica leaves when idle as
a model does, `glyd ps` shows each (`NAME (replica 2 of 4)`), and the model's name unloads or pins them all. A request names the model as before: the
replicas are not names of their own. What a replica holds of a conversation (its cache) is its own: a conversation's next turn may go to another
replica and run its prompt again there.

A streamed chat (`/v1/chat/completions` with `"stream": true`) of a model with replicas goes on where its replica ends before the reply does (its
program died, or was ended at its drain time): another replica is asked for the rest, and its events follow on the same stream under the reply's
id, so the client sees no gap and no event twice. A request is sent again at most twice. The service keeps the reply's tokens as the replica's
events give them (it asks each replica for them, `return_token_ids`, and takes them out of the events of a client that did not ask), and the next
replica goes on from those tokens (`glyd_resume_token_ids`, docs/serve-api.md): the reply's thinking, its tool calls, its grammar or
`response_format`, its stop strings and a seed's draws are where they were, so a greedy reply goes on as one replica would have written it,
and a sampled one with a `seed` does too where the model is served with `exact_replies` (without it the same seeded request already differs
between two runs of one server, and a continued one differs as much). `max_tokens` bounds the whole reply and the usage counts the whole reply. Not continued, and cut as before: several choices (`n`),
`echo`, `continue_final_message`, and the other routes. A reply that had said how it ended when its replica was lost is closed by the service
(`data: [DONE]`); its usage chunk, where one was asked for and had not come, is not sent.

## Another program on the GPU

A loaded model shares the GPU with whatever else runs (a game, another engine). Where another program takes GPU memory and leaves less than 512 MiB free,
the model's server gives memory back without dropping a request: a mixture of experts whose experts are in the expert cache first keeps fewer of them on
the GPU (the others copied in from the computer's memory as they are asked for, as on a smaller card; no request is sent back for it), then its KV cache
is made smaller. Slower, the same replies. Once the program has let its memory go for 10 seconds, both are as large as they were again. `glyd ps` prints
what each model gave back under its table, for example

```
Qwen/Qwen4-35B-A3B:wren: GPU memory taken by another process: 12359 MiB since 2026-12-11T05:25:57Z; the expert cache holds 3105 MiB of its 6142 MiB
on the GPU since 2026-12-11T05:25:57Z (the other experts are copied in from the computer's memory as they are asked for)
```

and `glyd ps --json` has each model's figures as `gpu_pressure` (the KV cache's `cache_bytes` and `cache_planned_bytes`, the expert cache's
`expert_cache_bytes` and `expert_cache_planned_bytes`: now and as loaded). The models of the service see each other's memory as another program's too; the
service's margin (`--models-memory-margin`, 768 MiB) normally keeps them from it. [The server's page](serve-api.md) (GPU memory another program takes) says
which experts' places are made fewer and which are kept.

The service asks its models' servers for these figures side by side, 1.5 s for all of them: one that does not answer in that time (busy, or stuck) is listed
under the table as `NAME: its server did not answer the service within 1.5 s (busy, or stuck)`, and as `"answering": false` in `glyd ps --json`, while the
others are shown as usual. A service started by an older glyd is said to be running and older, to be restarted with this glyd (`glyd service stop`, then
`glyd service install` or `glyd service`), by `glyd ps`, `glyd stop` and `glyd service pin`; this glyd sends it nothing.

## Managing the models over HTTP

A program on this computer (a tray app, a GUI) or, where the operator allows it, on another one, manages the models through the service: it pulls one with its
progress, deletes one, loads and unloads one, and follows every change.

| Request | What it does |
|---|---|
| `POST /api/pull` (Ollama's), `POST /v1/glyd/pull` | `{"model": NAME, "stream": true}`: the model fetched from the Hub into the store `glyd pull` uses. NAME is a name (`qwen3.8:27b`, `granite4.2:3b:wren`) or a Hub id (`ORG/NAME[:LEVEL]`), never a path; a lossy level fetches its pre-packed repo where the Hub has one, as `glyd pull` does. Off unless the operator starts the service with `--allow-pull`, but for a download that a person says yes to on Glyd Code's screen (below). |
| `DELETE /api/delete` (Ollama's), `POST /v1/glyd/delete` | `{"model": NAME}`: the model's files taken out of the store (the Hub cache's directories of its repos, and their packed copies), as `glyd rm NAME` does, by the names the store knows. A model that is loaded and idle is unloaded first; one that is in use, being loaded, pulled or deleted is not removed (409). |
| `POST /v1/glyd/load` | `{"model": NAME, "keep_alive": T}`: the model loaded; the answer comes when it is ready (`{"loaded": true, "secs": ...}`). `keep_alive` as in a request (below). |
| `POST /v1/glyd/settings` | the settings a screen shows, and a change of one, which is kept in the config file (Glyd Code's own screen asks it): `{"do": "show", "model": NAME}`, `fits` for the longest context, `check` and `save` with `key` and `value`. `{"do": "health"}` is what `glyd doctor` finds, `{"do": "mend", "mend": NAME}` says what Glyd would mend and does it where the answer's `shown` is sent back as `yes` (`start`, `login`, `kernels`, `downloads`, `resume`, `look`, `download`, `install`), `{"do": "logs"}` is the last lines of the logs without what people wrote. From this computer's own address alone, whatever `--allow-remote-manage` says. |
| `POST /v1/glyd/unload` | `{"model": NAME}` or `{"all": true}`: what `glyd stop` sends. |
| `GET /v1/glyd/events` | Server-sent events, one JSON object each: first `status` (what `/v1/glyd/service` says), then each change as it happens (below). Behind the API key, as `/v1` is; it needs no secret. |

A pull streams JSON lines as Ollama's clients read them. The first says what `glyd fit` says of the model on this computer before anything is fetched:
`{"status": "glyd fit: ORG/NAME loads on this machine at LEVEL, N tokens of context"}`, or `does not load on this machine:` and why (no GPU, too little memory),
with `glyd.fit` holding `fits`, `level` and `context` (`fits` is null where it could not be told). The pull goes on either way. Then `{"status": "pulling manifest"}`; then one line that says the size before a byte is fetched (`"ORG/NAME: 16.4 GB in 9
files, 16.4 GB to download, 120 GB free on the disk"`, with the numbers in `glyd`: `total`, `missing`, `disk_free`, the `repo`, whether it is a level's
`pre_packed` repo, its `license` and how the Hub `gated` it, null where it does not); then the model's license in a line of its own, as `glyd pull` says it:
`{"status": "License: NAME. Model card: URL"}` (`License: no license stated on the Hub. ...` where the Hub states none); then for each file
`{"status": "pulling FILE", "digest": ..., "total": BYTES, "completed": BYTES}` as it comes in; then `verifying sha256 digest`,
`writing manifest` and `success`, or `{"error": ...}`. With `"stream": false` the answer is one object at the end. The model is checked before anything is
downloaded as `glyd pull` checks it (the engine runs it, its weights are bf16), and a disk without room for it and 1 GiB more refuses it (507). The licence
and the gate are the Hugging Face Hub's: a model the operator's token may download is one the service pulls, with nothing to accept of Glyd's own; a gated
model it cannot reach is refused 403 before anything is fetched, saying it is gated and how to get access (accept its terms on its page, signed in to the Hub,
then `glyd login` in the account the service runs as). `license` is `{"name", "id", "link", "card"}`: `name` the license as the Hub states it (the card's
name of an `other` one) or null where it states none, `id` the card's `license`, `link` where the card says its text is, `card` the model card's page. The
model's LICENSE, use policy and NOTICE files are fetched with it. A file that is here already is not fetched again, and a pull that was cut off goes on
from where it stopped (each large file is checked against the Hub's SHA-256). A client that leaves stops the pull, as Ollama's does (`ollama pull` stopped with
Ctrl-C, or a program that closes the connection, whether the pull streams or not): what it fetched stays, and the next pull of the model goes on from there. A
second pull of the same model while one runs is refused (409) and can follow the first on the events.

The events: `loading`, `ready` (with `load_secs` and `gpu_bytes`), `load_failed` (with `error`), `unloaded` (with `reason`: `idle`, `keep_alive`, `stop`, `deleted`,
`ended` where its program stopped by itself, `shutdown`), `evicted` (unloaded to make room `for` another), `pulling` (`completed` and `total` bytes; the first
with the model's `license`), `pulled` (with its `license`), `pull_failed` (with `error`), `pull_cancelled` (its client left) and `deleted` (with `freed_bytes`). Each has `event`, `name` (as `glyd ps` shows it), `model` (the repo and level its server runs) and
`time`. A comment line comes every 15 s while nothing happens; at most 32 watchers follow at once.

What each of these requests needs (all but the events change what is loaded or stored):

- **The account's secret.** Each carries `X-Glyd-Auth: TS.MAC`, where `TS` is the time in seconds and `MAC` the hex HMAC-SHA256, keyed with the secret in
  `~/.local/state/glyd/service.secret` (a file only your account can read), of `glyd-control`, the service's port, the method, the path, `TS` and the hex SHA-256 of
  the body, joined by NUL bytes. It is good for one request, for a minute, at that port; the secret itself is never sent. `glyd stop`, `glyd service stop` and
  `glyd service pin` make it so. A request without it is refused (403), whatever the API key.
- **This computer's own address**, unless the operator starts the service with `--allow-remote-manage` (`GLYD_ALLOW_REMOTE_MANAGE=1`, `allow_remote_manage = true`
  in the config file's `[global]`): a request from another address is refused (403) before its secret is read. That holds for `glyd stop`'s unload, the pins and
  the shutdown too.
- **For a pull, the operator's word**: `--allow-pull` (`GLYD_ALLOW_PULL=1`, `allow_pull = true`). Without it a pull is refused (403) with how to turn it on.
  One download is fetched all the same: the one that a person says yes to on Glyd Code's screen, in the terminal's list of models or on its page. Their yes is good for that
  model, once, begun within a minute and no larger than they were shown; going on after a stop takes a new one. It reaches `glyd code` with the key that it gives its screen
  alone, and `glyd code` signs that request, to `POST /v1/glyd/pull`, for the service. A program or a shell that Glyd Code starts has no such key, and is refused as any other.

A tray app of your account reads the secret file and signs its requests. A request for a model still loads it (and Ollama's `keep_alive: 0` with no prompt still
unloads it) with the API key alone, as before.

### An Ollama client

An unmodified Ollama client cannot send `X-Glyd-Auth`. Ollama itself takes every request from this computer unsigned, and so does the service when the operator
starts it with `--allow-unsigned-local` (`GLYD_ALLOW_UNSIGNED_LOCAL=1`, `allow_unsigned_local = true` in `[global]`):

```
glyd service --allow-pull --allow-unsigned-local
OLLAMA_HOST=127.0.0.1:PORT ollama pull ORG/NAME     # the progress bars, the fit first
OLLAMA_HOST=127.0.0.1:PORT ollama rm ORG/NAME
```

What it opens, and what it does not:

- Only Ollama's own routes: `POST /api/pull`, `DELETE /api/delete`, `POST /api/create`, `POST /api/copy`. Glyd's (`/v1/glyd/pull`, `delete`, `load`, `unload`,
  `pin`, `shutdown`) and an abort of every request carry the secret still.
- Only from this computer's own address (127.0.0.1, ::1). From another address the secret is needed whatever the flags; `--allow-remote-manage` does not change
  that. A name that DNS points here and another web page's script are refused before, as for every request.
- A request that sends `X-Glyd-Auth` has it checked: a wrong one is refused.
- A pull by such a client still needs `--allow-pull`, and the API key guards `/api` as before (an Ollama client sends none, so with `GLYD_API_KEY` set it is refused, 401).
- Any program or user of this computer that reaches the port can then pull and delete models, as with Ollama. Leave it off on a computer you share.

Without the flag an unsigned pull or delete is refused (403), and the answer says which flag allows it. `ollama rm` asks `/api/show` first, then unloads
the model (`keep_alive` "0s") before the delete.

## Variants

A variant is a name over a model that carries what a request to it gets where the request says nothing itself: a system prompt, messages put before the
conversation, sampling defaults, and for its server a Jinja chat template, a context and a number of users. It holds no weights. Make one from an Ollama Modelfile:

```
FROM granite4.2:3b:wren
PARAMETER temperature 0.3
PARAMETER stop "<|im_end|>"
PARAMETER num_ctx 16384
SYSTEM """You answer in French, briefly."""
MESSAGE user Bonjour
MESSAGE assistant Bonjour ! Que puis-je faire ?
```

```
glyd create fr -f Modelfile      # the variant fr (glyd show fr prints its Modelfile; glyd ls lists it)
glyd cp fr fr-copy               # a copy; glyd cp granite4.2:3b:wren g is a second name for the model
glyd serve fr                    # its base, with its settings
glyd rm fr                       # the variant alone: its base stays
```

`FROM` is a model's name or Hub id, never a file; `PARAMETER` takes `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stop` (more than once), `num_predict`,
`repeat_penalty`, `presence_penalty`, `frequency_penalty`, `repeat_last_n`, `typical_p`, `mirostat`, `mirostat_tau`, `mirostat_eta`, `num_ctx` (the context) and
Glyd's own `users`; `SYSTEM`, `MESSAGE ROLE TEXT`, `TEMPLATE` (Jinja, as a model's `tokenizer_config.json` has its template), `LICENSE` and `ADAPTER` are read.
`ADAPTER` names a PEFT LoRA adapter: its directory (`adapter_config.json` and `adapter_model.safetensors`; a path relative to the Modelfile, as Ollama reads it, is
kept as its whole path) or its Hub id (`ORG/NAME`, downloaded when the variant is first served). The variant is served with the adapter under its own name: `glyd
serve NAME` runs every request with it, as Ollama runs a model made with `ADAPTER` (docs/serve-api.md, LoRA adapters). What Glyd does not take is refused by its
name, with its line: a Go template (Ollama's `{{ .Prompt }}`), a GGUF adapter (llama.cpp's form), a parameter it has no field for. Variants are kept in Glyd's
cache, `variants/NAME.json` (and `NAME.jinja` for a template).

The service serves a variant over its base: a request for it goes to the base's server with the variant's system prompt (where the request has none), its messages
(before the request's) and each sampling default the request does not set written into it, through the OpenAI, Anthropic and Ollama APIs alike. So two variants of one
base load the base once. A variant that sets a context, users, a template or an adapter needs a server of its own: its base is started with them (an adapter as
`--lora NAME=ADAPTER`, the variant's name, which the request names), and its memory is that load's.
`/v1/models` lists each downloaded model and variant, and each model that Ollama, LM Studio or llama.cpp keeps on this computer and Glyd reads (`ollama:NAME:TAG`, a file by its name; `/api/delete`
refuses those: they are not Glyd's). Each has its `status`, as mistral.rs's list has it: `loaded`, `loading` (its program is starting; `load` has the `bytes` that are on the GPU, `of` those it
takes there) or `unloaded` (a request that names it loads it), and each downloaded model with its `license` as its downloaded model card states it (as a pull gives it,
above; null where no card of it is here, which `glyd pull` fetches), as `/api/tags` does too. It lists each variant with `"variant": true` and its base as `parent` (a variant's status is its server's: its
base's, or its own where it sets a context), `/api/tags` with `"variant": true` and `parent_model`; `/api/show` of a variant says
its Modelfile, its parameters and its system prompt. `POST /api/create` (Ollama's fields: `from`, `system`, `template`, `parameters`, `messages`, `license`, or an older
client's `modelfile`; `files`, `adapters` and `quantize` are refused by name) and `POST /api/copy` (`source`, `destination`) make one over a downloaded model, and
`/api/delete` takes one out; each carries the account's secret, as the other requests above do.

## Probes, metrics and stopping

`GET /health` (up), `GET /ready` (takes requests; 503 while draining), `GET /version` (the build's version, which is every model's), and KServe's `GET /v2/health/live`, `/v2/health/ready` (400 while draining, as the protocol has a false) and `/v2` (the server's metadata) are open; `GET /metrics` (Prometheus text: models loaded, requests, refusals, in flight) needs the key where one is set, unless `--metrics-no-auth` is given. With `--access-log` the service writes a line for each request that it answers itself, and a model's server, in its own log, one for each that it answers. The service answers each connection on a thread of its own, up to 1,024 at once, or half its open-file limit less 256 where that is fewer (each connection passed to a model's server holds two files); the soft open-file limit is raised to the hard one at the start, and the start says the number. One client address (an IPv4 address, or an IPv6 /64: `--ipv6-share-prefix`) holds at most a quarter of them (`--max-connections-per-address N`; 0 for a proxy that is every client's one address). Past either, a connection is answered 503 `too many connections` with `Retry-After: 1` at once and let go (over TLS it is closed with no answer), and the service goes on; where the system will not start a thread for a connection, that connection is answered 503 the same way and the service goes on. `GET /health` says `connections`: `open`, `most`, and `full` where its own connection took the last place. Each request the service passes to a model's server tells that server the caller's address, signed with this account's secret, so the model's server keeps its shares of connections, request bodies and media decoding for each caller, not one for every caller behind the service (docs/serve-api.md, Connections).

SIGTERM drains: `/ready` answers 503 for `--drain-delay SECS` (0 by default) while requests are still served, then no new request for a model is taken (503), the ones in flight finish, up to `--drain-timeout SECS` (30), then the models are unloaded and the service exits 0 (1 if some were still running at the bound). `glyd service stop` and `restart` of the service that `glyd service install` made send that SIGTERM on Linux and macOS, so the replies being written finish within the bound (launchd may end the program before it); on Windows, and for a service run by hand, `glyd service stop` is the immediate stop.

## What is open

- It listens on 127.0.0.1 unless `--host` says otherwise. On its own address, a loopback `--host` too, it refuses a Host that is not a loopback or container name and an Origin that is not its own, as `glyd serve` does; CORS is off. Requests are bounded as `glyd serve`'s are (headers 64 KiB and 30 s, body 128 MB and 120 s).
- It loads only models that are downloaded already (`glyd pull`, or a pull over HTTP where the operator turned that on: above): a request cannot make it fetch a model
  unless it carries the account's secret and the operator allowed pulls, and it takes no path.
- The routes other servers' clients call outside `/v1` are behind the key too: `POST /invocations` (SageMaker's), `POST /chat_tokenize` (TGI's), and SGLang's
  `POST /parse_function_call` and `/separate_reasoning` go to the model the body's `model` names (a field of Glyd's for the last two: SGLang's bodies name none); `GET /health_generate` and `GET /tokenizer_info` are a model's own reads (`?model=NAME`, else a loaded model's, as below); `GET /load`
  is the service's own requests in flight (`{"server_load": N}`); `POST /abort_request` goes to every loaded model and answers how many requests they asked to end,
  and with no `rid` (every request) it is a request that manages the models: it carries the account's secret and comes from this computer's own address, as above,
  and the service sends it to each model with the secret's MAC for that model's port. `GET` or `POST /ping` is open, as `/health` is.
- `GLYD_API_KEY` (in the unit's environment) guards `/v1`, as for `glyd serve`. The token endpoints under other servers' names (`POST /tokenize`, `/detokenize`, `/apply-template`) are behind it too, and go to the model the body's `model` names, as a `/v1` request does. A model's own reads, `GET /v1/glyd/info?model=NAME` (and its other names, `/info`, `/model_info`, `/server_info`, `/memory_status` ...) and `GET /props?model=NAME`, are the named model's (loaded if it is not); with no name they are a loaded model's.
- `glyd stop` and `glyd service stop` carry a MAC (HMAC-SHA256, good for one request and a minute) made with a secret in a file only your account can read
  (`~/.local/state/glyd/service.secret`, mode 0600; the secret is never sent), so another user of the computer cannot stop your models. The same secret lets `glyd ps`, `stop` and
  `run` know that the program on the port is your service, for that port, before they send it a key or a prompt: a program that took the port first cannot prove it (and `glyd run` then runs a copy of its own).
- Each model's program binds a port the system chooses (port 0) and says it in its log, so no other program can take it between a choice and the bind.
- Without an API key, another user of a shared computer who can reach 127.0.0.1 can send the models prompts, as with any server on a loopback port. On a shared computer set `GLYD_API_KEY`.

## Files

Each model's program writes `~/.local/state/glyd/logs/service-MODEL-TIME.log`; when a model does not come up, the answer to the request says why, with the log's last lines.

`glyd service install` writes `~/.config/systemd/user/glyd.service` (Linux; `loginctl enable-linger $USER` starts it at boot rather than at login) or
`~/Library/LaunchAgents/com.getglyd.glyd.plist` (macOS), or on Windows a scheduled task `GlydService` that runs at your logon with your rights: its trigger and its account are yours alone, so a standard account makes it, and so does an administrator's window that is not elevated (where Task Scheduler still refuses it, your Run key's value `GlydService` starts the service at logon instead). Where nobody is logged on at the desktop (a machine reached over SSH) Task Scheduler starts nothing: `glyd service install` and `start` then start the service themselves for a standard account; an administrator's session says that it starts at the next logon, and `glyd service` runs it there until then. The logon is one at the desktop: over SSH `glyd service install` and `start` start the service at once, and after a restart of the computer it waits for that logon, or for `glyd service start`; `glyd service uninstall` removes either. `glyd ps` shows each model's GPU memory where it is known.

On macOS the agent is of the `Interactive` process type, so that launchd does not slow a model that someone waits for. A service installed by an earlier version gets it with `glyd service install` again.

What starts the service again when it ends by itself (an error, or ended by another program) is the system's manager: systemd three seconds after a failure, launchd at once
whenever it ends. On Windows nothing does before the next logon, or `glyd service start`. `glyd service stop` ends it on each of the three until it is started again
or the next login. After a restart a model is loaded again by the next request for it (at once where its section of the config file has `load_on_startup = true`), and a pin set
with `glyd service pin` is gone (`pin = true` in its section stays). A model's server that ends by itself is started again by the next request for the model.
