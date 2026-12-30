# Serving and the APIs

```bash
glyd serve granite4.2:3b
```

`serve` loads the model and answers on `http://127.0.0.1:8000`. The chat page is at `/`. `run` starts the same server. The page draws
tables, code and flowcharts, runs the HTML a model writes in a sandboxed frame (Preview: no network, no reach into the page), and its menu
has the writing speed and the GPU, CPU and RAM live ([the API reference](api.md#the-chat-page)).

After the release script, a background service is also running on `127.0.0.1:11434`. It loads a model when a request names it
and unloads it when idle, and holds two at a time by default:

```bash
glyd pull granite4.2:3b
curl localhost:11434/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"granite4.2:3b","messages":[{"role":"user","content":"hi"}]}'
glyd ps                  # what is loaded, and when it is unloaded
glyd stop granite4.2:3b  # unload it now (glyd stop --all)
glyd service install     # run it at every login; glyd service runs it in this terminal
```

The service loads only models already pulled, and `glyd run` chats through it where it runs. Its options (`--keep-alive`,
`--max-loaded`, `--port`) and what it leaves open are in
[the service page](service.md).

## Options

| Flag | What |
| :--- | :--- |
| `--port N` | The port. Without it, 8000, then each next port up to 8020 that is free. With it, that port or a refusal. |
| `--host H` | Listen on H. Without it, only this computer, and a request whose Host or Origin is not this computer's is refused (421, 403). A loopback H keeps both checks; an address that is not loopback keeps the Origin check, lets in any Host the computer has, and needs an API key or `--insecure-no-auth` to start (`--allowed-hosts` and `--allowed-origins` list names). |
| `--context N` | The context in tokens (`--ctx` is the same). Without it, what fits: [Models](models.md) has each family's default. It can be as long as the model's own limit (131,072 tokens and more on models that have it) where the memory holds its keys and values: `glyd fit MODEL --context N` says what that takes before anything is loaded, and a context past the model's limit is refused with the limit. |
| `--users N` | How many requests run at once, 4 by default: 1 to 128 for a model on one GPU, as many as its memory holds (the server says how many; `glyd fit MODEL --users N` says it before anything is loaded); a model over several GPUs, as many as every GPU holds beside its part. A model with an operation that takes one sequence runs one request at a time, and the rest wait in order. The draft model that comes with Gemma 4 guesses for up to 16 users at once (up to 64 on an H100 or another whole Hopper GPU); a server of more does not load it, and says so at its start. |
| `--draft DIR` | A draft model to guess ahead with, by its folder. One that belongs to the model (Gemma 4's, or a block draft model: DFlash, DFlash 2 and DSpark) guesses from what the model has read, and one of any other family that has the model's tokenizer from a cache of its own. A block draft model guesses for every user at once, on a model that one GPU holds whole; not yet beside a Llama, Mistral, Qwen2 or Qwen3 model without experts, whose start says so. |
| `--no-draft` | No guesses ahead. A Qwen3.5, Qwen3.6, Qwen3.8, Qwen4 or Nemotron 3 release ships a draft head, which the server loads where there is room and the whole model is on one GPU, and which guesses for every user at once. On a GPU that the model fills, its room comes out of the cache: every user's context stays, and fewer finished conversations are kept for reuse. Gemma 4 comes with a draft model, a small model of its own, which guesses for up to 16 users at once (up to 64 on an H100 or another whole Hopper GPU). Both take memory: without `--context`, on a GPU the model and its conversations fill, each conversation is shorter with one than without it, and the plan says how long it would be without. A draft head shortens no conversation below 16,384 tokens: where it would, it is left out, and the plan says which `--context` makes room for it. `--no-draft` leaves it out and gives the room back. |
| `--with MODEL2` | A second model served by the same process on the same GPU, on `--with-port N` (else the next free port after the first's). Each has its own server; the first loads and takes up to half of the memory left for its sequences, then the second loads in the rest. |
| `--host-memory GIB` | The computer's memory a mixture of experts may use for its experts. |
| `--chat-template FILE` | A chat template file (Jinja) in place of the model's own, or for a model that ships none. A file that does not parse stops the start, with its line. |
| `--chat-template-kwargs JSON` | Default arguments for the chat template, as `'{"enable_thinking": false}'`. A request's `chat_template_kwargs` go over them key by key. |
| `--no-think` | Thinking off unless a request turns it on: the default argument `enable_thinking` false. |
| `--reasoning-budget N` | The most tokens a reply's thinking may be where the request names no budget (`thinking_token_budget`): after N the thinking is closed and the answer follows. 0 is no thinking, -1 no bound. |
| `--reasoning-effort-map JSON` | What the template is given for a request's `reasoning_effort`: another effort (`'{"xhigh": "high"}'`) or template arguments (`'{"low": {"enable_thinking": false}}'`). |
| `MODEL:LEVEL` | A level: [Choosing a level](levels.md). |

The sampling a request gets where it names none is the model's own (`generation_config.json`), or the server's: `--temperature X`, `--top-p X`,
`--top-k N`, `--min-p X`, `--repetition-penalty X`, `--presence-penalty X`, `--frequency-penalty X`.

## The config file and the environment

Every flag above can also be an environment variable, `GLYD_` and the flag's name in capitals (`GLYD_CONTEXT=8192`, `GLYD_NO_THINK=1`), or a key of one
config file that `glyd serve` and `glyd service` both read, with a section for each model:

```toml
[global]
context = 8192

[model."granite4.2:3b"]
level = "wren"
temperature = 0.7
chat_template_kwargs = { enable_thinking = false }
```

A flag goes over the environment, the environment over the file, the file over the default. `glyd config show serve MODEL` prints the merged settings and where
each came from. [The config file](config.md) has every key, the file's place and the shell completion (`glyd completion bash`).

## The key

```bash
GLYD_API_KEY=secret glyd serve granite4.2:3b
```

With a key, every path under `/v1` needs `Authorization: Bearer secret`, and so do `/tokenize`, `/detokenize`, `/apply-template` and `/props`. `/`, `/health`, `/version` and `/stats` stay open. Put the key in
the environment: a `--api-key` flag shows in `ps`. With `--host` set to an address other than this computer's, anyone who
can reach it can use the model: use a key, and serve TLS or use an SSH tunnel or a VPN.

## HTTPS

```bash
GLYD_API_KEY=secret glyd serve granite4.2:3b --host 0.0.0.0 --tls-cert server.pem --tls-key server-key.pem
curl --cacert ca.pem https://my-host:8000/v1/models -H 'Authorization: Bearer secret'
```

`--tls-cert` and `--tls-key` (PEM files) serve HTTPS on the same port, every route with it. `--tls-client-ca FILE` asks each client for a certificate that
authority signed and refuses one without (`--tls-client-auth optional` serves those too). A renewed certificate is loaded on `kill -HUP` or when the files
change, with no restart and no reply cut. A certificate that has expired, or a key that is not its own, stops the start with the file's name.
[The API reference](api.md) has the details (TLS on the listener); `glyd service` takes the same flags.

## What it answers

| Path | What |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI chat, JSON or a stream. Tools, `response_format` (`json_object`, `json_schema`), `tool_choice`, and vLLM's `guided_*` fields. |
| `POST /v1/completions` | A plain completion; `suffix` makes it fill in the middle for a model that has the tokens. |
| `POST /v1/responses` | OpenAI's Responses API. Finished responses are kept in memory (bounded: `--responses-store`), so `previous_response_id` goes on from one and `GET`, `DELETE /v1/responses/ID` read and drop it. |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic's Messages API, for the Anthropic SDKs and Claude Code: thinking blocks, tools, streaming. |
| `POST /v1/audio/transcriptions`, `/v1/audio/translations` | The text of a file of speech, for a model that reads audio (below). |
| `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/ps`, `/api/version` | Ollama's API, for programs that talk to Ollama. `--ollama-port N` listens on Ollama's port too, where it is free. |
| `GET /v1/models`, `/v1/models/ID` | The one model. `id` is the name you started it with. |
| `POST /v1/glyd/tokenize`, `/v1/glyd/detokenize` | A request's prompt counted and, with `"return_tokens": true`, its token ids and a chat's rendered text; ids back to text. Nothing runs. Also at `/tokenize`, `/detokenize` and `/apply-template`. |
| gRPC, with `--grpc-port N` | For a router that speaks gRPC to its engines: vLLM's services (NVIDIA Dynamo's sidecar asks them), Shepherd Model Gateway's, and gRPC's health service. [The API reference](api.md) has them. |
| `GET /health` | `{"status":"ok"}`, no key needed. |
| `GET /version` | `{"version": "..."}`, the build's version; no key needed. |
| `GET /v1/glyd/info` | What the server is and holds: model, level, precision, device, limits, memory; and how it serves the model: the chat template, what the template can do (tools, thinking, a system message), the modalities and the defaults. `GET /props` says these as llama.cpp's clients read them, `/api/show` as Ollama's do. |
| `GET /stats` | The scheduler's counts. |

A first request with `curl`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say pong."}],"max_tokens":64}'
```

Every reply has a `system_fingerprint` (`glyd-VERSION-HASH`): the same for as long as the build, the model, its level and the
settings that can change a reply are the same, across restarts too. [The API reference](api.md) says what it covers.

A thinking model thinks before it answers. To turn that off for a request, send
`"chat_template_kwargs": {"enable_thinking": false}`; `run` and `serve` take `--no-think`, which turns it off for every
request that does not ask for it. To bound it, send `"thinking_token_budget": 256` (or start the server with
`--reasoning-budget 256`): after that many tokens of thinking the server closes it and the model goes on to its answer.

Errors are OpenAI's shape: `{"error": {"message", "type", "param", "code"}}`. A prompt past the context is 400 with the code
`context_length_exceeded`; a wrong key is 401 `invalid_api_key`.

### Speech to text

A model that reads audio (the Muse Spark family) writes down a file of speech of up to ten minutes, where an OpenAI client asks for it:

```bash
curl -s http://127.0.0.1:8000/v1/audio/transcriptions -F file=@talk.mp3 -F language=en
```

WAV, FLAC, MP3, Ogg, M4A and AAC files are read. `/v1/audio/translations` writes the same in English. A model that reads no audio refuses the request and says
what to serve. Every format was tried on a running server, but no release has written down real speech through these routes yet; [the API reference](api.md) has their fields and bounds (Speech to text).

## The API on one machine, the model on another

New. `glyd render` answers the same API without a model or a GPU of its own: it turns requests into tokens, sends those to one or more engines, and turns
the tokens that come back into text, tool calls and reasoning.

```bash
GLYD_API_KEY=ENGINES-KEY glyd serve MODEL --engine-api --host 10.0.0.5     # on the machine with the GPU
GLYD_ENGINE_KEY=ENGINES-KEY glyd render --engine http://10.0.0.5:8000      # anywhere
```

Both must be the same release of Glyd. Images, audio and LoRA adapters do not go through it yet. [The API reference](api.md) has the rest.

## The full reference

Every field the server reads, refuses or ignores, the states from loading to failed, the exit codes and the status file are in
the [API reference](api.md) (the contract, `glyd-serve/1`). The background service is in [its own page](service.md).
