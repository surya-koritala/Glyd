# Features of 0.46.1 tried with published programs and models, 2026-12-30

One RTX 6000 Ada (48 GB), Linux, driver 595.91.07, built from this branch. Each part says what was typed, what happened and what was not tried.

| Feature | Result | Mended here |
| :--- | :--- | :--- |
| Models in Ollama's folder | works for `lfm3:1.7b`; `gemma4:latest` (E4B) does not run and says why | the reason was a list of tensor names |
| The server runs tools | works | the guide's example names a published tool server |
| `glyd mcp` | works | the guide says to pass `HF_HOME` on |
| New weights while the server runs | works | no request could be made where `glyd service` had never run |
| `glyd render` | works | nothing |
| Goodput | works | an example load in the guide lacked its number of users |
| Speech to text | every format is read; no release has written down speech | the documentation says so |
| Text diffusion | LLaDA2.2-mini answers | it was refused; its replies were broken where a request named no temperature |

## Models in Ollama's folder

Ollama 0.40.26 pulled `lfm3:1.7b` and `gemma4:latest` into its own folder and was stopped. Then:

```
glyd ls
glyd fit ollama:lfm3:1.7b
glyd run ollama:lfm3:1.7b
glyd serve ollama:lfm3:1.7b --context 16384 --users 4
glyd rm ollama:lfm3:1.7b
```

`glyd ls` listed both. LFM3 answered in the chat, and served it held two turns, wrote a tool call and found a word in a prompt of 8,285 tokens. `glyd rm` took Glyd's
copy out. Every file of Ollama's folder had the same size and time after it all as before.

`gemma4:latest` is Gemma 4 E4B. The engine does not have its per-layer embeddings, so it does not run. The refusal listed the names of tensors that layers sharing
another's keys and values still hold; it now says the per-layer embeddings and names Gemma 4 12B.

## The server runs tools

`@modelcontextprotocol/server-filesystem` 2.6.0 on Node 24.24.0, over a folder of two text files, with LFM3-1.7B. The config file names the program and two of its 18
tools. `tools.py` asks:

- a question whose answer is in a file: the model read it and answered;
- one that needs the folder listed first: two calls, the right answer;
- for `/etc/hostname`: the tool server refused the path, the call is told as `failed`, and the model said so;
- with `tool_choice: none`: no call;
- in a stream (`in_progress`, then `completed`) and through `/v1/responses` (an `mcp_call` item);
- with a tool of the client's own: the call went back to the client.

With no `tools` in the config file none is offered, and the server's line lists what there is. The tool server ended with the server. Not tried: a tool server over HTTP, the bounds on calls, time and bytes.

## `glyd mcp`

The MCP Inspector 2.21.0, on its command line, started `glyd mcp` and called its tools:

- `models`, `ask` and `plan` answered, with `glyd serve` or `glyd service` running;
- `start` and `stop` loaded and unloaded a model of the service with `--allow-start`, and are not there without it;
- `ask` with nothing running, and `embed` with no embedding model, answered with what to do.

The Inspector passes on few variables, so with the models under `HF_HOME` elsewhere `plan` said that nothing was downloaded until `HF_HOME` was given to it too. Not
tried: a picture through `ask`, vectors through `embed`.

## New weights while the server runs

`glyd serve ./wdir/chat --weights-dir ./wdir`, with LFM3-1.7B in `wdir/chat` and LFM3-1.7B-Base in `wdir/base`; `weights.py` makes the requests.

- To the base weights and back: four prompts gave the same text and the same log-probabilities as a server started on the base weights, and as the first server before.
- A reply of 1,200 tokens that was running when the new weights were asked for ended whole on the old ones.
- A request without the account's secret, a path outside the folder and a name that is not there were refused, and nothing changed. While paused the server answered 503.
- The default sampling stays that of the first directory, as documented: the chat model's repetition penalty of 1.1 held for the base weights too.

The secret is a file that only `glyd service` wrote, so on a new computer every such request was refused. A server started with `--weights-dir` now writes it.

## `glyd render`

`glyd render --engine http://127.0.0.1:8000` before a `glyd serve --engine-api` of LFM3-1.7B, asked the same as the engine itself (`render.py`): a chat, a tool call, a JSON
schema, log-probabilities and a stop string gave the same replies; a stream, `/v1/messages`, `/v1/responses` and eight requests at once answered. The engine's key was
not taken from a client, and a picture was refused in words. Started before the engine, it waited for it. With the engine killed inside a reply the client got
503 with the reason, and so did `/ready`. Not tried: several engines, two computers.

## Goodput

`glyd bench` with Qwen4-35B-A3B at wren: a list of rates, a search between two rates, a load in bursts and a target that nothing can meet. The search went
past the highest rate that held and came back to it; the share of good requests, the counts and the rates agree with each other in every result, and the impossible target
gave a goodput of 0. No other program measured the same server beside it.

## Speech to text

`speech.sh`: one public-domain recording of 24 seconds, made into WAV (16, 24 and 32 bits; one, two and six channels), FLAC, MP3, Ogg Vorbis, Ogg Opus, M4A and AAC, sent to a server.
Each was read at its right length, one with the wrong name's ending too. WebM, ALAC and a text file were refused in words. 72 seconds were cut in three pieces with the
right times; `text`, `verbose_json`, a stream and the translation route answered, and `srt` was refused with the reason. The model was a small random one, so the
text means nothing: **no release has written down speech through these routes**.

## Text diffusion

`glyd run inclusionAI/LLaDA2.2-mini:penguin` and `glyd serve` of it, 16-bit weights on the one GPU.

It was refused at first: its config names groups of experts that its own code does not use beside a block's shared choice, and six settings that ask for nothing. Read
now, it did a sum right, wrote a correct function, told a cat's name from the turn before and found a word in a prompt of 8,315 tokens. The same request gave the same reply twice and in a
stream; four at once were each answered; `GLYD_DENOISE=confidence` answered too. What it cannot take (a schema, log-probabilities, penalties, `logit_bias`, `min_tokens`) was refused by name.

A request that named no temperature was drawn at 1, and its reply had broken sentences; it now takes the likeliest tokens, as the model's card has it. Tools are refused: its
template's calls are not read yet. Its replies were not compared with another engine's.

## A quantized 2B

`openbmb/MiniCPM5-2B-GPTQ` ran and served: the chat, two turns, a tool call and a prompt of 8,196 tokens. Despite its name the file is in AWQ's format, so this says nothing more about GPTQ files.
