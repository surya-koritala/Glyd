# A file of requests: glyd batch

`glyd batch` runs a file of requests through a model and writes the answers to a file, with no server to start and no client to
write. The files are in OpenAI's batch format, so a file made for OpenAI's Batch API, or for vLLM's `run-batch`, runs as it is.

```bash
glyd batch granite4.2 requests.jsonl answers.jsonl
```

## The request file

One JSON object a line, each with a `custom_id` of its own:

```json
{"custom_id": "q1", "method": "POST", "url": "/v1/chat/completions", "body": {"messages": [{"role": "user", "content": "Name three rivers."}], "max_tokens": 64, "temperature": 0}}
{"custom_id": "q2", "method": "POST", "url": "/v1/completions", "body": {"prompt": "The capital of France is", "max_tokens": 8}}
```

`url` is one of `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, `/v1/rerank` and `/v1/score`, and
`body` is the request as that route takes it ([API reference](api.md)). A file with a line that is not a request (not JSON, no
`custom_id`, a `custom_id` that another line has) is refused before the model loads, with the lines named.

## How it runs

The model is loaded as `glyd serve` loads it: the same flags (`--context`, `--users`, a level, `--chat-template`, ...), the same
`GLYD_` variables and the same config file. It listens on 127.0.0.1 alone, on a port the system gives it, in plain HTTP (the TLS
settings of `glyd serve` are not used for it), under a key made for the run (not your `GLYD_API_KEY`), and each line goes to that
server's own handler. So a line's answer is the API's answer to the same request, and the scheduler runs as many lines at
once as the plan holds; `--users N` asks the plan for more. `--by-prefix` sends the lines in the order of their prompts' text, so that
lines that begin alike (a long shared document, a common system prompt) run together and reuse what the cache keeps.

## The answers

Each request answered with a 2xx status is one line of the output file, in the batch output format:

```json
{"id": "batch_req_...", "custom_id": "q1", "response": {"status_code": 200, "request_id": "batch_req_...", "body": {...}}, "error": null}
```

The lines are in the order the answers come, not the order of the request file: match them by `custom_id`. A request answered with an
error status, and a line that is not sent (a `url` it does not take, `"stream": true`), is a line of the errors file
(`--errors FILE`; by default the output's name with `.errors.jsonl`, as `answers.errors.jsonl`), and the run goes on. A line on the
standard error says how many lines are answered, how many failed and about how long is left. The two files are never written through
a symbolic link (a name that is one is refused), a file the run makes is readable by you alone, and on Linux and macOS a file of
another user's is refused.

## Stopping and going on

A run that stops part way (Ctrl-C, a kill, a server that went away) is started again with the same command. It reads both files and
sends only the lines that neither has an answer for; a line that the stop cut off in the middle is taken off the end of its file first.
No `custom_id` is written twice. SIGTERM stops a run as it stops a server: the requests in flight are answered and written first,
then the run says it stopped and ends with status 1. To send the failed lines again, move the errors file away and run the same command.

## Exit status

| Status | Meaning |
|---|---|
| 0 | every line of the request file has its answer in the output file |
| 2 | every line has a line, some of them in the errors file |
| 1 | the run did not finish (or did not start); the same command goes on from where it stopped |

## Against a server that is running

`glyd batch --against http://HOST:PORT requests.jsonl answers.jsonl` sends the file to a server that is already running, any
OpenAI-compatible one, in place of loading a model. A key is sent only where you say which: `--api-key-env NAME` sends the key the
environment variable `NAME` holds (`GLYD_API_KEY=... glyd batch --against https://... --api-key-env GLYD_API_KEY ...`), and
`OPENAI_API_KEY` is read for OpenAI's own API alone (`https://api.openai.com`). A key kept for one server is not sent to another
unasked. The key goes over `https://`, or over `http://` to this computer (`localhost`, `127.0.0.1`, `::1`); to send it over plain
`http://` to another computer, where anyone on the way can read it, add `--send-key-over-http`. The key is never written to the output
file, the errors file or a line on the standard error.
`--in-flight N` sets how many requests are sent at once: by default twice what the server says it runs at once (a Glyd server says it
in `/v1/glyd/info`), else 16.

Not built yet: OpenAI's `/v1/files` and `/v1/batches` routes on the server, and input or output files given as URLs.
