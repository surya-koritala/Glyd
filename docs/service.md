# The background service

`glyd service` keeps one program running that owns the API port, loads a model when a request names it, unloads it after it has been idle, and holds more
than one model at a time. After `install.sh` on Linux with an NVIDIA GPU it is a user unit of your account: it answers on `127.0.0.1:11434` from then on and at
every login, with no command typed (`GLYD_NO_SERVICE=1` in front of `sh` leaves it out; `glyd service uninstall` takes it out).

```
glyd pull gemma4:12b:wren                      # download a model (by name or Hub id)
curl localhost:11434/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma4:12b:wren","messages":[{"role":"user","content":"hi"}]}'    # loads it; the answer streams as with glyd serve
glyd ps                              # what is loaded, for how long, and when it is unloaded (or that it is pinned)
glyd service pin gemma4:12b:wren               # keep it loaded once it is loaded (glyd service unpin to let it go)
glyd stop gemma4:12b:wren                      # unload it now (glyd stop --all)
glyd run gemma4:12b:wren                       # a chat through the service (its model, no second copy on the GPU)
glyd service install | uninstall | status | stop
```

The service is a supervisor: each model is a `glyd serve` of its own on a loopback port, so a model has the server's behaviour as it is (constrained decoding, tools, the
kept KV cache) and leaves the GPU by its program ending, which frees all of its memory. The service passes the request through and streams the answer back.

| | |
|---|---|
| `--port N` | The port. Fixed (11434, where Ollama's clients also look). A port in use is an error that names the program that has it, never a move to another port. `glyd ps`, `stop` and `run` read `--port N` or `GLYD_SERVICE_PORT=N`. |
| `--keep-alive T` | How long a model stays loaded after its last request: `90s`, `5m` (the default), `2h`, `0` (unload at once), `never`. A model's section of the config file, and a request's `keep_alive`, go over it for that model (below). |
| `--max-loaded N` | The most models held at once. Where the GPU's memory can be read (nvidia-smi) models are held by memory: a load first unloads the least recently used idle models until the model's footprint (measured when it first loaded) fits beside what is free, and this is only a ceiling (16). Where it cannot (a Mac, AMD), it is the count (2). A request for a model when every loaded one is busy waits up to 30 s, then is answered 503; a load that fails for want of memory is tried again once with the idle models unloaded. |
| `--context N`, `--users N`, `--temperature X` and the other sampling defaults | Passed to each model's `glyd serve`. |
| `--config FILE` | The config file, in place of the default one (below); `none` reads no file. |
| `--chat-template FILE`, `--chat-template-kwargs JSON`, `--no-think`, `--reasoning-effort-map JSON`, `--reasoning-budget N` | The chat template's file and defaults and the default budget of a reply's thinking, passed to each model's `glyd serve` ([its page](serve-api.md) says what each does). A template file that does not parse stops the service's start, with its line. `GET /v1/glyd/info?model=NAME` says what a model is served with. |
| `--host H` | An address of your choice. One that is not this computer's own needs `GLYD_API_KEY` or `--insecure-no-auth` (else the service does not start), and gives the warning `glyd serve` gives. `--allowed-origins` and `--allowed-hosts` as for `glyd serve`. |

## The config file

The service reads [the config file](config.md) at its start (`glyd/config.toml` in `$XDG_CONFIG_HOME`, else `~/.config`; on Windows `%APPDATA%`; `--config FILE` or
`GLYD_CONFIG` names another): `[global]` holds the flags above under their names with `_` for `-`, and each model has a section of its own, by the name a request asks
for it under.

```toml
[global]
keep_alive = "10m"
max_loaded = 2

[model."gemma4:12b"]
level = "wren"            # a request for gemma4:12b is served at wren
context = 16384
keep_alive = "1h"         # this model's own, over the service's
pin = true                # kept once loaded: not unloaded when idle, nor to make room (glyd stop still unloads it)
chat_template_kwargs = { enable_thinking = false }
```

Each model's `glyd serve` is started with its section over `[global]`; a flag of the service, or its environment variable (`GLYD_` and the flag's name:
`GLYD_KEEP_ALIVE=10m`, `GLYD_CONTEXT=8192`), goes over the file for every model. A key the file does not have stops the start, named; so does a model's section that its server would refuse (a chat template file that does not parse, with its line; a keep-alive that is no time). `glyd config show service`
prints what the service would start with and where each value came from; `glyd config show serve NAME` the same for one model. `glyd service install` writes a
`--config FILE` given to it into the unit with its whole path; the default file needs nothing. `glyd ps`, `stop` and `run` find a service whose port the file sets.

## Each model's keep-alive, loading and pins

A request sets how long its model stays loaded when it is idle, from that request on: Ollama's `keep_alive`, in the body of any request that names a model
(`/api/chat`, `/api/generate` and the `/v1` ones alike). A time as a string (`"10m"`, `"1h30m"`, `"90s"`), a number of seconds, `0` (unloaded as the request
ends), or a negative number or `"-1"` (no end). A request with none gives the model its own again: its section's `keep_alive` in the config file, else the
service's `--keep-alive`. So two models told different times unload at their own times. What is not a time is refused (400).

```
curl localhost:11434/api/chat -d '{"model":"gemma4:12b:wren","messages":[]}'                    # loads the model, runs nothing
curl localhost:11434/api/chat -d '{"model":"gemma4:12b:wren","messages":[],"keep_alive":-1}'    # loads it, kept until told otherwise
curl localhost:11434/api/chat -d '{"model":"gemma4:12b:wren","messages":[],"keep_alive":0}'     # unloads it now (not loaded for that)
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

`glyd ps` shows when each model unloads, `pinned`, or `never`; `/v1/glyd/service` has for each model `keep_alive_secs` (null: no end), `unload_in_secs`,
`expires_at` and `pinned`.

## Probes, metrics and stopping

`GET /health` (up), `GET /ready` (takes requests; 503 while draining) and `GET /version` (the build's version, which is every model's) are open; `GET /metrics` (Prometheus text: models loaded, requests, refusals, in flight) needs the key where one is set. SIGTERM drains: no new request for a model is taken (503), the ones in flight finish, up to `--drain-timeout SECS` (30), then the models are unloaded and the service exits 0 (1 if some were still running at the bound). `glyd service stop` is the immediate stop.

## What is open

- It listens on 127.0.0.1 unless `--host` says otherwise. On its own address, a loopback `--host` too, it refuses a Host that is not a loopback or container name and an Origin that is not its own, as `glyd serve` does; CORS is off. Requests are bounded as `glyd serve`'s are (headers 64 KiB and 30 s, body 128 MB and 120 s).
- It loads only models that are downloaded already (`glyd pull`): a request cannot make it fetch a model, and it takes no path.
- `GLYD_API_KEY` (in the unit's environment) guards `/v1`, as for `glyd serve`. The token endpoints under other servers' names (`POST /tokenize`, `/detokenize`, `/apply-template`) are behind it too, and go to the model the body's `model` names, as a `/v1` request does. A model's own reads, `GET /v1/glyd/info?model=NAME` and `GET /props?model=NAME`, are the named model's (loaded if it is not); with no name they are a loaded model's.
- `glyd stop` and `glyd service stop` carry a MAC (HMAC-SHA256, good for one request and a minute) made with a secret in a file only your account can read
  (`~/.local/state/glyd/service.secret`, mode 0600; the secret is never sent), so another user of the computer cannot stop your models. The same secret lets `glyd ps`, `stop` and
  `run` know that the program on the port is your service, for that port, before they send it a key or a prompt: a program that took the port first cannot prove it (and `glyd run` then runs a copy of its own).
- Each model's program binds a port the system chooses (port 0) and says it in its log, so no other program can take it between a choice and the bind.
- Without an API key, another user of a shared computer who can reach 127.0.0.1 can send the models prompts, as with any server on a loopback port. On a shared computer set `GLYD_API_KEY`.

## Files

Each model's program writes `~/.local/state/glyd/logs/service-MODEL-TIME.log`; when a model does not come up, the answer to the request says why, with the log's last lines.

`glyd service install` writes `~/.config/systemd/user/glyd.service` (Linux; `loginctl enable-linger $USER` starts it at boot rather than at login) or
`~/Library/LaunchAgents/com.getglyd.glyd.plist` (macOS), or on Windows a scheduled task `GlydService` of your own account that runs at every logon with your rights (no administrator; `glyd service uninstall` removes it). `glyd ps` shows each model's GPU memory where it is known.
