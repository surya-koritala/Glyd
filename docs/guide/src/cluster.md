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

The routes, their fields and their replies are those of [Serving and the APIs](serve.md): the same code answers. Each machine reads the
request, writes the prompt with the model's chat template and reads the reply for its thinking and its tool calls. The machine that
coordinates the cluster gets the prompt's tokens and gives the reply's tokens back, over the connection the machines already trust each
other by. The key is checked there, for each request.

`--responses-store N` with `up` or `join` keeps the last N replies of the Responses API in that machine's memory, for
`previous_response_id` and `GET /v1/responses/ID`; without it none is kept, as with `glyd serve`. They are found on the machine that
answered, with the key they were asked for with.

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
| The machine that coordinates does not answer | 503 | `machine_unreachable` | 5 |
| The machines run two releases of Glyd, or hold two revisions of the model | 503 | `cluster_differs` | |
| A machine was lost, and the reply could not go on | 500 | `machine_lost` | |

The message says it in words: for two releases, both of them. The libraries of OpenAI and Anthropic try again by themselves after a 503.
`GET /ready` answers 200 when a request would run now, else 503 with the reason; it needs no key.

## Who can reach it

The API listens on the computer's own address alone, on every machine, and answers no web page of another site. To use it from another
computer, tunnel to it: `ssh -L 9750:127.0.0.1:9750 MACHINE`. Port 9749 of the machine that coordinates is the cluster's own, on its own
address too. No prompt and no reply is written to a log.
