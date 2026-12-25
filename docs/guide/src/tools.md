# Connecting tools

`glyd connect [TOOL]` finds the server that runs here (ports 8000 to 8020, then Ollama's 11434, or `--port N`) and prints
what each tool needs, with the real port and model. It changes nothing and never prints a key. Start a server first
(`glyd serve MODEL`).

| Tool | What it is given | `glyd connect` |
| :--- | :--- | :--- |
| OpenAI SDKs, LangChain `ChatOpenAI`, aider | `OPENAI_BASE_URL=http://127.0.0.1:8000/v1`, `OPENAI_API_KEY` (any, or the server's key) | `openai` |
| Claude Code, Anthropic SDKs | `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`, `ANTHROPIC_API_KEY` | `anthropic` |
| `ollama` libraries, LangChain `ChatOllama` | `OLLAMA_HOST=http://127.0.0.1:8000` (`--ollama-port 11434` for programs that look at Ollama's port) | `ollama` |
| Open WebUI (container) | its Ollama and OpenAI connections set to the server | `open-webui` |
| Continue | `~/.continue/config.yaml`: a chat model through the OpenAI API | `continue` |
| OpenCode | a provider of its own through the OpenAI API (`glyd code` opens it with nothing to set up, [below](#opencode-glyd-code)) | `opencode` |

The model name can be anything: the server answers with the one it runs. `GET /v1/models` shows it. Without a key set, any
key works; with `GLYD_API_KEY` set on the server, use that key.

An agent that sends many tool definitions needs more context than the default (the [Models](models.md) page has each
family's): start the server with `--context N`.

## Containers

A container on Linux reaches a server on this computer only from the host's network (`docker run --network=host ...`). Docker
Desktop and Podman reach it as `host.docker.internal` and `host.containers.internal`, and the server's Host check answers those
two names and no others. A server started with `--host 0.0.0.0` is open to the network (the Origin check stays on, and any Host the computer has is let in): give it a key.
`glyd connect open-webui` prints the whole `docker run` line.

## Agent frameworks

An agent framework is an OpenAI or Anthropic client that sends its tools with every request, so it is given what the table above
gives those clients: the server's base URL and a key (any, or `GLYD_API_KEY`). Claude Code, LangChain and aider are in the table;
`glyd connect` prints their lines. What the two frameworks below need besides:

**OpenAI Agents SDK** (`pip install openai-agents`). Give the agent a model made with a client that has the server's address:

```python
from openai import AsyncOpenAI
from agents import Agent, OpenAIChatCompletionsModel, Runner, function_tool, set_tracing_disabled

set_tracing_disabled(True)  # without this the SDK sends its traces to OpenAI's servers
client = AsyncOpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")

@function_tool
def get_weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"

agent = Agent(name="Assistant", tools=[get_weather], model=OpenAIChatCompletionsModel(model="glyd", openai_client=client))
print(Runner.run_sync(agent, "What is the weather in Paris?").final_output)
```

`OpenAIResponsesModel(model="glyd", openai_client=client)` in its place uses the Responses API, which the server speaks too (it is the SDK's own default).
With `ModelSettings(tool_choice="get_weather")` the agent's first call is forced.

**LlamaIndex** (`pip install llama-index-llms-openai-like`). Its `OpenAILike` model takes the base URL as `api_base`, and a `FunctionAgent` refuses a model
that is not told it calls functions (`LLM must be a FunctionCallingLLM`):

```python
import asyncio
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai_like import OpenAILike

def get_weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"

llm = OpenAILike(model="glyd", api_base="http://127.0.0.1:8000/v1", api_key="none", is_chat_model=True, is_function_calling_model=True)
agent = FunctionAgent(tools=[get_weather], llm=llm)

async def main():
    print(await agent.run(user_msg="What is the weather in Paris?"))

asyncio.run(main())
```

`FunctionAgent(..., initial_tool_choice="get_weather")` forces its first call. LlamaIndex counts the tokens of a chat with tiktoken, which fetches its table from the Internet
the first time: on a computer with no network, call `set_global_tokenizer(lambda text: text.split())` (from `llama_index.core`) before the agent runs.

With `--tool-strict forced`, the default, a call the framework forces (`tool_choice` naming a function, or `required`) is held to the tool's schema by a grammar: its
arguments are of the schema's types, enums and bounds, and every key the schema's `required` names is there. A call the model makes of its own accord is read from the model's markup and held to the schema only where the
tool says `"strict": true` (both in the [API reference](api.md), Calls held to their schemas). An agent sends every tool's schema with each request, and a long
task grows the chat: start the server with a context to fit it (`--context N`, above).

## OpenCode: glyd code

```sh
cd my-project
glyd code qwen3.8:27b
```

opens [OpenCode](https://opencode.ai), a coding agent for the terminal, in this folder and already working on that model, on this computer. OpenCode is a
project of its own, with its own licence and its own releases: Glyd ships none of it, and where it is not installed `glyd code` prints its install line and ends.

- **The model.** Where a `glyd serve` or the background service runs here already, its model is used, and `glyd code` alone is enough. Else the model you
  name is loaded, and let go when OpenCode ends. The first line says which model answers, at which level, and with how much context. OpenCode
  ends with `glyd code` too: where that is killed, OpenCode and what it started are ended, and the model it loaded is let go.
- **Context.** An agent's instructions and tools are thousands of tokens before your first word. `glyd code` asks for 65,536 tokens where the model holds
  them at the same level, and says so where fewer than 32,768 are left. `--context N` sets it. OpenCode is told the server's window, and shortens its
  history before that is full.
- **Your own settings stay yours.** Glyd's settings are given to that one start of OpenCode, in its environment. No file of yours is changed, and your other providers
  stay in its list of models. Its free cloud models are hidden for that start.
- **What can leave this computer.** OpenCode's own two agents, `build` and `plan`, work on Glyd's model whatever a project's `opencode.json` says. An agent
  that a project adds and gives another model keeps that model, so work handed to it goes to that model's provider.
- **Which servers are used.** An agent runs the commands its model asks for, so each of its requests goes to a server that has proved, for that request, that it
  was started by your own account. Where the server has ended, OpenCode says so and nothing is sent. Another server you trust can be put in OpenCode's own
  settings: `glyd connect opencode` prints them.
- **OpenCode's own words** follow `--`: `glyd code MODEL -- --auto`, `glyd code MODEL -- run "TASK"` for one task with no screen. Words that would replace the
  model, the server, the folder or the page's address are refused before anything is loaded.
- **Going on with a conversation.** When OpenCode ends, `glyd code` prints the command that opens the conversation again on Glyd's model, such as
  `glyd code MODEL -- --session ID`. (OpenCode's own line for it, `opencode -s ID`, opens it with your own settings.) A conversation begun on another
  provider's model goes on with Glyd's from there.

`--dir FOLDER` works in another folder. `--web` opens OpenCode's page in the browser in place of its screen in the terminal: it listens on this computer alone,
behind a password made for that start, and the link that opens it signs you in once, within five minutes; Ctrl-C in the terminal ends it. `glyd code` needs OpenCode 2 or later.

## Coding agents

An agent sends its instructions and every tool's schema with each request: Claude Code's are about 11,800 tokens before the task's first word, so start
the server with room for them and the work (`glyd serve MODEL --context 65536`). Each agent below was run against a server through a task that takes
tool calls (read a file, write another, say what was in it); the model's words decide how well it works, so give it a model that calls tools.

**Claude Code.** `ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=none claude`. Add `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` so that it
does not call its maker's other services. `claude -p "TASK" --allowedTools Read Write` runs one task without asking.

**Continue** (its editor extension and its command line `cn`, `npm i -g @continuedev/cli`). Both read `~/.continue/config.yaml`, which `glyd connect continue`
prints; `cn` called its tools with those settings as they are. `cn -p "TASK" --auto` runs one task with its tools allowed; each session is kept in
`~/.continue/sessions/`.

**OpenCode** (`curl -fsSL https://opencode.ai/v2/install | bash`). `glyd code` opens it with nothing to set up (above); `glyd connect opencode` prints the
settings for `~/.config/opencode/opencode.json`, for a session you start yourself. `opencode run --standalone --auto "TASK"` runs one task with its tools allowed.

**Hermes Agent** (`pip install hermes-agent`, Python 3.11 to 3.13, in a virtual environment of its own: it pins its packages). Give it the server as a custom
provider in `~/.hermes/config.yaml`:

```yaml
model:
  provider: custom
  default: glyd
  base_url: http://127.0.0.1:8000/v1
  api_key: none
  context_length: 65536
  max_tokens: 8192
```

`context_length` is the server's `--context`. Set `max_tokens` too: without it Hermes asks for the whole context as its reply, and the server refuses a
request whose prompt and reply cannot both fit ("Context length exceeded" in Hermes's words). `hermes chat -q "TASK" -Q -t file` runs one task with its file
tools. At its first run it downloads a command scanner of its own into `~/.hermes/bin`.

**Reasoning efforts.** A client may send any of OpenAI's efforts (`reasoning_effort`, or the Responses API's `reasoning.effort`) to a model whose template
takes others: the server gives each the nearest the template takes (Qwen4's takes `low`, `high` and `xhigh`: `none` and `minimal` are thinking off, `medium`
is `high`, `max` is `xhigh`). `--reasoning-effort-map` changes it effort by effort (the API reference, The chat template's arguments).

## What is checked

The clients are checked in [tests/clients/](https://github.com/surya-koritala/Glyd/tree/main/tests/clients): `run.sh URL [KEY]`
runs the OpenAI, Anthropic, Ollama, LangChain and Open Responses checks, each with the newest release of its library, against a
running server; `agents_check.sh URL` runs Claude Code, Continue's `cn`, OpenCode and Hermes Agent, each in a throwaway environment, through the task above and
checks the file each wrote, its reply and its record of the session; `openwebui_check.py URL --tools` checks an Open WebUI container, a tool of its own
called through each of its connections. All of them but OpenCode ran against Qwen4-35B-A3B at wren on a 24 GB card on 2026-12-10
([the record](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/m3-verification-2026-12-10/clients)). Open WebUI runs a tool and asks for the
reply in a chat of its own page; to a caller of its API it hands the model's call, which is what the check sees.

`tiny_check.py` is what the GPU job runs against a small random model made there. Its words are random characters, so it checks what a client can rely on whatever the
weights write: the OpenAI, Anthropic, Ollama and LangChain clients, and the two agent frameworks above, each through a forced tool call, the tool run with its arguments,
the result sent back and the model's reply. The tool each is given is the schema its call is checked against, which the check reads off the request the framework sent, so a
framework that loosens a tool's schema is found. Every forced call has a seed (greedy decoding where the API has none) and a token budget past what a call takes.

If you try another tool, say how it went in an [issue](https://github.com/surya-koritala/Glyd/issues).

## Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
model = client.models.list().data[0].id
r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Hi"}], max_tokens=64)
print(r.choices[0].message.content)
```

