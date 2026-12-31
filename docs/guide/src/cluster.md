# A cluster's API

`glyd cluster` runs one model on several computers (an experiment: [Several GPUs and Starlings](multi-gpu.md) says what it needs and
how the machines join). Every machine of the cluster answers the API that `glyd serve` answers, at its own `127.0.0.1:9750`. The
reply is the same whichever machine is asked, and a program on any of them asks its own computer.

`glyd cluster up` prints the address, the model's name and the file with the key:

```
READY: open http://127.0.0.1:9751/...
  API: http://127.0.0.1:9750/v1 (OpenAI's and Anthropic's; Ollama's at /api), model MODEL
  its key (good while the cluster runs here): .../coordinator/api-key
```

The key is good for an hour at a time, and `up` makes it good for another as long as it runs: a program that read it once keeps its
access. An hour after `up` has ended the key opens nothing any more, and the next start writes a new one. To take it back at once:
`glyd cluster revoke-token .../coordinator/token.json --state-dir .../coordinator`.

```bash
export OPENAI_BASE_URL=http://127.0.0.1:9750/v1 OPENAI_API_KEY=$(cat .../coordinator/api-key)
curl $OPENAI_BASE_URL/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Name three rivers."}]}'
```

| Client | Where it asks | What it is given |
| --- | --- | --- |
| OpenAI's libraries, and tools that take an OpenAI address | `http://127.0.0.1:9750/v1`: chat completions, completions, Responses, models | the key as the API key |
| Anthropic's libraries | `http://127.0.0.1:9750`: Messages, and its count of tokens | the key as the API key or as the token |
| Ollama's | `http://127.0.0.1:9750`: `/api/chat`, `/api/generate`, `/api/tags`, `/api/show`, `/api/version` | the key in the `Authorization` header: `Bearer KEY` |

`glyd connect TOOL` prints the lines that set up Claude Code, Open WebUI, Continue, OpenCode and others, each ready to paste, with the address and
the model of the machine it is asked on:

```bash
export GLYD_API_KEY=$(cat .../coordinator/api-key)
glyd connect claude-code --port 9750
```

The routes, their fields and their replies are those of [Serving and the APIs](serve.md): the same code answers. Each machine reads the
request, writes the prompt with the model's chat template and reads the reply for its thinking and its tool calls. The machine that
coordinates the cluster gets the prompt's tokens and gives the reply's tokens back, over the connection the machines already trust each
other by. The key is checked there, for each request.

`--responses-store N` with `up` or `join` keeps the last N replies of the Responses API in that machine's memory, for
`previous_response_id` and `GET /v1/responses/ID`; without it none is kept, as with `glyd serve`. They are found on the machine that
answered, with the key they were asked for with.

## More models on the same machines

A cluster runs the model it was started with and, beside it, others that come and go. They are asked for on the machine that coordinates:

```bash
glyd cluster run glyd/Qwen3.8-9B-linnet --on 1,2   # as soon as those machines hold it
glyd cluster ps                                    # every model: its state, its machines, and why one waits
glyd cluster stop glyd/Qwen3.8-9B-linnet
```

- A model runs on two machines or more, those that `--on` names or any that hold it. Each needs its files: `run --fetch` downloads them there first
  ([below](#a-models-files-on-each-machine)), without it nothing is downloaded. `--ctx`, `--sessions`, `--drafts` and a level after the name
  (`MODEL:penguin`) are as with `up`.
- It waits while the machines have too little memory, and `ps` says what is missing. No model that runs is moved or ended to make room. One that the
  free memory of a single machine holds is not cut in parts: `ps` says so, and `glyd serve` runs it there.
- What was asked for stays asked for, over a restart of `up` and with a standby, until `stop`. A model whose machine is lost is placed again on those
  left, where they hold it. One whose load fails again and again is `paused`, with the reason; `glyd cluster resume MODEL` tries it once more.
- Up to four models run on one machine at once and 16 in a cluster, the one it was started with among them.
- A request that asks for a model that was stopped, or that never was, is refused at once. A reply that runs as its model is stopped ends with an
  error, never as if it were whole.

The key that `up` writes is for every model of the cluster, now and later, where the cluster was made with this release. To give access to one model
alone, make a key for it: `glyd cluster key MODEL` prints the file it is in, and `up` keeps it good beside its own. Where a standby goes on in the
first machine's place such a key ends within the hour: make a new one there. A cluster that an older release made keeps a key for its one model;
`glyd cluster widen-key` asks before it changes that.

Every further model on a machine has ports of its own there. Where a firewall is between the machines, let through TCP 9741 to 10352 among them, or,
for the further model with number s on machine k+1 (s from 1 to 3), 9766 + s + 10k and the 16 ports from 9841 + 128s + 16k.

The API at port 9750, on every machine, answers for the model the cluster was started with. Another one is asked on the machine that coordinates, at
the cluster's own port, by the digest that `ps --json` gives as its `files`; chat completions alone are answered there, with every field below named:

```bash
curl http://127.0.0.1:9749/v1/chat/completions -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "FILES", "messages": [{"role": "user", "content": "Name three rivers."}],
       "max_tokens": 200, "temperature": 0, "top_p": 1, "seed": 1}'
```

## A model's files on each machine

```bash
glyd cluster fetch glyd/Qwen3.8-9B-linnet            # to every machine, or --on 2,3
glyd cluster ps                                      # how far each machine is, and why one waits
glyd cluster cancel glyd/Qwen3.8-9B-linnet
glyd cluster delete glyd/Qwen3.8-9B-linnet --on 3    # asks first; --yes does not
```

- `join` says, before it asks to serve, that the operator may do both on that machine. Only these words, and `run --fetch`, download anything.
- Each machine downloads from the Hub for itself, into the Hub's cache of the user who runs `join` there and with that user's own Hub login; a token
  goes to no other machine. The machine that coordinates has the files first, also where `--on` does not name it, and the others bring the same
  revision.
- A machine that has the files downloads nothing. One without the room says how much it lacks and starts once that is there; what other downloads
  still need of the same disk counts as taken. A failed download is tried again after 15 seconds, then ever more slowly up to 5 minutes. A machine with
  `HF_HUB_OFFLINE` set says so and tries nothing.
- `cancel` keeps what has come, and a later `fetch` goes on from there. A download ends with the `join` that runs it, and goes on with the next.
- `delete` removes the folder of a model that the cluster downloaded to a machine from the Hub's cache there, for every program on it; a model its user had already
  stays, and `ps` says so. It is refused where the cluster runs the model or was
  asked to, and each machine looks again whether it serves the model right before it deletes. It leaves a folder that can only be read, and what a
  link leads to. What Glyd itself made of a model there stays: `glyd rm MODEL`.

## See the cluster

`glyd cluster status` says it in a terminal, on any machine of the cluster: the model and whether it runs, each machine with the layers it
holds, its memory and its GPUs, what was measured between the machines, what each still downloads, and what needs a hand.

| What it prints | What it says |
| --- | --- |
| the first lines | each model, its level, whether it runs, loads or stopped, and which machine it waits for; its layers and parts, its context, and how many requests run and wait |
| `MACHINE` | each computer by its own name, with the one that coordinates and the one that stands by |
| `STATE` | `alive`, `leaving`, or `silent` and for how long |
| `HOLDS` | the layers it has, how many bytes they are, and whether they still load |
| `MEMORY`, `GPU` | what is free of what there is; of a GPU its load, its heat and its power too, where the driver says them |
| the lines below | between which machines how much goes through and how long a word takes there and back; what a machine still downloads; why one is not heard; and what needs a hand: another release of Glyd, a machine on Wi-Fi alone, memory that is on the disk |

The page says the same and keeps it up to date: `up` and `join` print its address on each machine, with the secret it opens with. It loads
nothing from another site, and it is drawn for a phone's width and for the dark too.

A program gets the record behind both, from `glyd cluster status --json` or, all but the machines' addresses, with the cluster's key from any
machine:

```bash
curl http://127.0.0.1:9750/v1/cluster -H "Authorization: Bearer $OPENAI_API_KEY"
```

| Field | What it is |
| --- | --- |
| `cluster`, `release`, `at_ms` | the cluster's id, the release of Glyd on the machine that coordinates, and when it said this |
| `coordinator` | the place in `machines` of the one that coordinates; `null` where that is not known |
| `machines` | each with the ids of its members (`nodes`: one for each GPU), its `state` (`alive`, `leaving`, or `silent` when nothing was heard of it for a while: `heard_ms`), why it is not heard or that it is back only now (`away`), what it says of itself (`facts`: name, release, system, processor, memory, disk, GPUs with their load, heat and power, networks) and its `downloads` (`done` of `total` bytes, `bytes_per_second`, `state`: `running`, `stalled` or `done`) |
| `links` | between which two machines (`from`, `to`) the bits a second and the microseconds there and back that were measured |
| `models` | each model that runs, the one the cluster was started with first, with its `level`, `context`, `layers`, how many requests run at once at most (`sessions`), run now and wait, its `phase` (`loading` with the parts that are ready, `ready`, or `lost` with the machines that do not answer) and its `parts`: which layers, how many bytes, on which machine |

A number a machine does not know (the power of a card whose driver does not say it) is left out. The numbers are a few seconds old at most:
each machine sends its own with the sign of life it gives the one that coordinates. They stay in the cluster: nothing of it is sent anywhere
else.

## Where a request's time went

The machine that coordinates notes of each request when it waited, when each machine had its input, ran its layers and sent the result on.
`glyd cluster trace` lists the last 50 on that machine, and with a request's id (the `id` of its reply, or the first letters of it) or `last`
it tells one: the tokens of its prompt and its reply, the model, how long it took and how it ended, and for each run of it how long it waited
for a place and was set up. Under that is a table with two rows for each machine, one for the time the prompt was read and one for the
reply:

| Column | What it says |
| --- | --- |
| `MACHINE`, `LAYERS` | which machine, and the first and the last of its layers |
| `ENGINE` | how long it ran its layers, and what part of its time that is, as with the next three |
| `WAITED FOR INPUT` | how long the machine before it, or the network, had not given it the next step |
| `FOR ITS TURN` | how long the step was there while the steps of other requests ran |
| `SENT` | how long it took to send the result on |

A machine that waits for its input most of the time waits for the others or for the network; one that is in its engine all the time holds
the others up, and would do better with fewer layers. The page shows the same under
Requests, and `glyd cluster trace last --chrome trace.json` writes every step to a file that a browser's trace viewer draws
(`chrome://tracing`, or Perfetto): a row for each machine. The clocks of two computers are never compared: how much a machine's row can be off
is in its name.

A program gets the same with the cluster's key: `GET /v1/cluster/traces`, and `/v1/cluster/traces/ID` for one with its steps. A key is told
of the requests it was used for, and of no other's. The page and the command show every request on the machine that coordinates alone. On a
machine that joined, `glyd cluster trace --key-file FILE` shows the requests of the key in that file; without one the command and the page say
where to ask, on a machine that stands by too. The traces are in the memory of the machine that coordinates and end with it. They hold
times, counts, the model's name, the machines' names and the reply's id: no prompt, no reply, no token. Where a client names its request itself
(`request_id`), that name is in the id and so is seen on the machine that coordinates.

## Measure a cluster

`glyd cluster bench` measures the cluster as [`glyd bench`](https://github.com/surya-koritala/Glyd/blob/main/docs/bench.md) measures a server,
with the same loads and the same file, and writes beside each figure what it was measured on: the machines, which layers each held, and how
busy and how warm each was meanwhile. `--compare` puts two results side by side, for two ways to divide a model or before and after a cable:

```bash
glyd cluster bench --loads short:1,4k:1 --runs 5 --out wifi.json
glyd cluster bench --loads short:1,4k:1 --runs 5 --out cable.json
glyd cluster bench --compare wifi.json cable.json
```

With `--eval gsm8k` or `--eval tools` it also counts the right answers to questions, and the right calls of tools, as `glyd bench` does.
`--compare` refuses two results of other models, levels or loads, and calls a difference that lies within the spread of the rounds none.
On a machine that joined the bench needs the key: `--key-file FILE`. Do not use the cluster for anything else meanwhile.

## Leave a cluster

`glyd cluster leave`, on a machine that joined, takes it out of its cluster: its `join` ends there, and `leave` prints the command for the
next step. The machine that coordinates says that the other left, and there

```bash
glyd cluster revoke NODE
```

takes it off the cluster's list, with the `NODE` that both screens print. (A machine whose `join` did not run as it left could not tell:
only its own screen says so.) The model's files it took stay in the folder `leave` names, with their size, until you remove them. The next
`glyd cluster join` there starts anew: a new key, which the first machine lets in as it lets in any other. The machine that coordinates does not
leave: Ctrl-C where `up` runs stops the cluster. Of two machines, the one left does not serve the model alone: for another cluster give
`up` a new `--state-dir`.

## What a cluster does not do yet

A request that asks for one of these is refused (400, or 501 for the routes) with the field's name, and nothing runs:

- a reply held to a form: `response_format` with a JSON schema or an object, `structured_outputs`, `grammar`;
- a tool the request forces (`tool_choice: "required"` or a function's name) and a tool's `strict: true`. Tools the model may call by itself
  work;
- `logprobs` and `prompt_logprobs`;
- `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `logit_bias`, `min_tokens`, `bad_words`, and the samplers past `temperature`,
  `top_k`, `top_p` and `min_p`. A penalty the model's own settings name is left out;
- images and other media;
- embeddings, scores and reranking, LoRA adapters, `/sleep`, the keys and values as files.

## Long replies, and a machine that is lost

A machine runs a reply for a minute at a time, and at most 1,024 tokens of it. A longer reply goes on in the next run, after the tokens it
has: the draws go on with the same seed at the count of tokens made, no token is there twice or missing, and the usage counts each once.
The next run goes on from what the machines hold of the reply. Where another request took its place between the two, it reads the prompt
and the reply so far again before its first token, so a long prompt has a pause there. What is read in one go rounds otherwise in the last
bits than what was written a token at a time, so from there on a choice between two nearly equal tokens can fall the other way than it
would have in one run.

A reply whose machine is lost waits, up to five minutes, until the cluster has planned without it, and then goes on after its tokens, the
prompt read again. If the cluster does not come back the stream ends with an error in its API's own form, never as if it were whole.

## When a request is refused

| What happened | Status | `code` | `Retry-After` |
| --- | --- | --- | --- |
| No key, a wrong one, or one that has ended | 401 | `invalid_api_key` | |
| The key does not allow it | 403 | `forbidden` | |
| The request itself: a field, a prompt longer than the context | 400 | `invalid_request` | |
| The model loads (a request waits 30 seconds for it first) | 503 | `model_not_ready` | 5 |
| The model could not start | 503 | `model_not_ready` | 10 |
| Too many requests run and wait: this one had no place for a minute | 503 | `busy` | 1 |
| The machine that coordinates does not answer; `glyd cluster status` says where it was asked | 503 | `machine_unreachable` | 5 |
| The machines run two releases of Glyd, or hold two revisions of the model | 503 | `cluster_differs` | |
| A machine was lost, and the reply could not go on | 500 | `machine_lost` | |

The message says it in words: for two releases, both of them. The libraries of OpenAI and Anthropic try again by themselves after a 503.
`GET /ready` answers 200 when a request would run now, else 503 with the reason; it needs no key.

## Who can reach it

The API listens on the computer's own address alone, on every machine, and answers no web page of another site. To use it from another
computer, tunnel to it: `ssh -L 9750:127.0.0.1:9750 MACHINE`. Port 9749 of the machine that coordinates is the cluster's own, on its own
address too. No prompt and no reply is written to a log.
