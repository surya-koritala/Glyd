# Connecting tools

`glyd connect` lists the tools it knows: those that are on this computer first, and which of them are connected to a Glyd server that runs (ports 8000 to 8020, then Ollama's
11434 and the port you gave the background service, or `--port N`). A tool that was set up for a server as it is no longer, on another port, with another model or another context, needs an update, and the list says why.
`--json` gives the list to a program.

`glyd connect TOOL` prints what one tool needs, with the real port and model. It changes nothing and never prints a key. Start a server first
(`glyd serve MODEL`). `glyd connect TOOL --write` puts it into the tool's own file ([below](#written-into-the-tools-file)), and `glyd connect TOOL --check` says whether the tool will work.

| Tool | What it is given | `glyd connect` |
| :--- | :--- | :--- |
| OpenAI SDKs, LangChain `ChatOpenAI` | `OPENAI_BASE_URL=http://127.0.0.1:8000/v1`, `OPENAI_API_KEY` (any, or the server's key) | `openai` |
| Claude Code, Anthropic SDKs | `ANTHROPIC_BASE_URL=http://127.0.0.1:8000`, `ANTHROPIC_API_KEY` | `anthropic` |
| `ollama` libraries, LangChain `ChatOllama` | `OLLAMA_HOST=http://127.0.0.1:8000` (`--ollama-port 11434` for programs that look at Ollama's port) | `ollama` |
| Open WebUI (container) | its Ollama and OpenAI connections set to the server | `open-webui` |
| Continue | `~/.continue/config.yaml`: a chat model through the OpenAI API | `continue` |
| OpenCode | a provider of its own through the OpenAI API (`glyd code` opens a build of it with nothing to set up, [below](#a-coding-agent-glyd-code)) | `opencode` |
| Codex CLI | a profile of its own, through the Responses API | `codex` |
| Qwen Code, Kilo Code, Pi | a provider in the tool's settings, through the OpenAI API | `qwen-code`, `kilo`, `pi` |
| Goose | a provider file of its own | `goose` |
| Cline (command line) | the `cline auth` line that sets it up | `cline` |
| Hermes Agent | `~/.hermes/config.yaml` | `hermes` |
| aider | `OPENAI_API_BASE`, `OPENAI_API_KEY`, and the model as `openai/NAME` | `aider` |

The model name can be anything: the server answers with the one it runs. `GET /v1/models` shows it. Without a key set, any
key works; with `GLYD_API_KEY` set on the server, use that key.

An agent that sends many tool definitions needs more context than the default (the [Models](models.md) page has each
family's): start the server with `--context N`.

## Written into the tool's file

```sh
glyd connect codex --write
```

shows what changes, writes it, and says how to start the tool. It does so for `codex`, `opencode`, `kilo`, `pi`, `qwen-code`, `goose`, `continue` and `hermes`.

- **Your settings stay.** Codex and Goose read a file of its own for Glyd, and yours is not opened. In the JSON files Glyd's entry is added, or renewed where it is
  there, and every other line stays as you wrote it, comments too. A default model you chose stays the default; the line that is printed starts the tool on
  Glyd's.
- **YAML files are not edited.** `continue` and `hermes` are written where there is no file yet. Where there is one, `glyd connect TOOL` prints the lines to add.
- **The file as it was** is kept beside it as `NAME.before-glyd`.
- **Taking it back.** `glyd connect codex --disconnect` gives the file back as it was, byte for byte, or removes it where there was none. Where you have changed the file since, only
  Glyd's lines go, what you wrote stays, and the file as it was until then is kept beside it.
- **No key is written,** only the name of the variable that has it, `GLYD_API_KEY`, which has to be set where the tool is started. With a
  key, the files of Continue and Hermes Agent are yours to write: the key would have to stand in them.
- **After another model** is served, run it again: the file has the model's name and its context. `glyd connect` says when one is behind.
- **From a terminal of your own.** In a shell of Glyd Code's agent `--write` and `--disconnect` are refused: the files of your tools are yours to change.

Where the server's context is short for an agent, `glyd connect` says so, with the command that starts it with more.

## Whether it will work

```sh
glyd connect codex --check
```

asks the server what the tool will ask it, and answers in one line each: that a server is there, that it takes the key, that the tool's own file names this server and its
model, that the context has room for an agent, and that the model calls a tool it is given, asked the way the tool asks. A line that is not right ends with what mends it, and the
command then ends with status 1. It does so for the tools that `--write` writes for; nothing is written, and the model answers for the last line alone: where its reply isn't that
call it is asked again, three times at most, for a model that calls tools well slips now and then too. With the background service that loads the model.

It has been run for each of the eight tools against a small LFM model on Linux ([the record](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/rtxa6000-connect-check-2026-12-30)).

## Containers

A container on Linux reaches a server on this computer only from the host's network (`docker run --network=host ...`). Docker
Desktop and Podman reach it as `host.docker.internal` and `host.containers.internal`, and the server's Host check answers those
two names and no others. A server started with `--host 0.0.0.0` is open to the network (the Origin check stays on, and any Host the computer has is let in): give it a key.
`glyd connect open-webui` prints the whole `docker run` line.

## Agent frameworks

An agent framework is an OpenAI or Anthropic client that sends its tools with every request, so it is given what the table above
gives those clients: the server's base URL and a key (any, or `GLYD_API_KEY`). Claude Code, LangChain and aider are in the table;
`glyd connect` prints their lines. What the frameworks below need besides:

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

**LangGraph** (`pip install langgraph langchain-openai`). Its nodes call a LangChain model, so a graph needs `ChatOpenAI` with the server's address, and nothing
of Glyd's own. Tools, checkpoints, a graph stopped before a tool and resumed, and streams work as with any other provider:

```python
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

def get_weather(city: str) -> str:
    """The weather in a city."""
    return "sunny"

llm = ChatOpenAI(model="glyd", base_url="http://127.0.0.1:8000/v1", api_key="none").bind_tools([get_weather])

graph = StateGraph(MessagesState)
graph.add_node("agent", lambda state: {"messages": [llm.invoke(state["messages"])]})
graph.add_node("tools", ToolNode([get_weather]))
graph.add_edge(START, "agent")
graph.add_conditional_edges("agent", tools_condition)
graph.add_edge("tools", "agent")
app = graph.compile(checkpointer=InMemorySaver())

out = app.invoke({"messages": [("user", "What is the weather in Paris?")]}, {"configurable": {"thread_id": "1"}})
print(out["messages"][-1].content)
```

**PydanticAI** (`pip install 'pydantic-ai-slim[openai]'`). An agent's `output_type` is held by the server's grammar, both as a tool (the default) and as a JSON schema
(`NativeOutput(Weather)`):

```python
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

class Weather(BaseModel):
    city: str
    days: int

model = OpenAIChatModel("glyd", provider=OpenAIProvider(base_url="http://127.0.0.1:8000/v1", api_key="none"))
print(Agent(model, output_type=Weather).run_sync("Three days in Paris: which city, how many days?").output)
```

**CrewAI** (`pip install crewai`). Say how long the server's context is, since CrewAI takes a model it does not know to have 8,192 tokens. Agents whose tasks
have `async_execution=True` ask at the same time, and the server runs as many at once as its `--users`:

```python
import os

os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"  # without these CrewAI reports its use to its makers
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Task

llm = LLM(model="openai/glyd", base_url="http://127.0.0.1:8000/v1", api_key="none", context_window_size=32768)
reporter = Agent(role="Reporter", goal="Say what is asked", backstory="You are brief.", llm=llm)
tasks = [Task(description=f"One line about {c}", expected_output="one line", agent=reporter, async_execution=True) for c in ("Paris", "Rome")]
last = Task(description="Say which of the two is larger", expected_output="one line", agent=reporter, context=tasks)
print(Crew(agents=[reporter], tasks=[*tasks, last]).kickoff())
```

CrewAI always leaves the choice of a tool to the model; `additional_params={"extra_body": {"tool_choice": "required"}}` in `LLM(...)` forces a call.
For a prompt too long for the model CrewAI makes a summary by itself (our checks do not cover that); with `respect_context_window=False` the program ends instead, with
CrewAI's words (`Context length exceeded`) and not the server's, which are in its log (CrewAI 1.15.56).

**Vercel AI SDK**, from TypeScript (`npm install ai @ai-sdk/openai-compatible zod`):

```ts
import { createOpenAICompatible } from '@ai-sdk/openai-compatible';
import { generateText, Output } from 'ai';
import { z } from 'zod';

const glyd = createOpenAICompatible({
  name: 'glyd',
  baseURL: 'http://127.0.0.1:8000/v1',
  apiKey: 'none',
  includeUsage: true, // the counts of a stream
  supportsStructuredOutputs: true, // a typed object is held to its schema by the server
});

const { output } = await generateText({
  model: glyd('glyd'),
  prompt: 'Three days in Paris: which city, how many days?',
  output: Output.object({ schema: z.object({ city: z.string(), days: z.number().int() }) }),
});
console.log(output);
```

`createOpenAI({ baseURL, apiKey })` of `@ai-sdk/openai` uses the Responses API, which works too. The SDK does not send a reasoning effort for a model it
does not know, unless the request's `providerOptions` have `openai: { forceReasoning: true, reasoningEffort: 'none' }`.

With `--tool-strict forced`, the default, a call the framework forces (`tool_choice` naming a function, or `required`) is held to the tool's schema by a grammar: its
arguments are of the schema's types, enums and bounds, and every key the schema's `required` names is there. A call the model makes of its own accord is read from the model's markup and held to the schema only where the
tool says `"strict": true` (both in the [API reference](api.md), Calls held to their schemas). An agent sends every tool's schema with each request, and a long
task grows the chat: start the server with a context to fit it (`--context N`, above).

**Errors.** A wrong key (401), a prompt longer than the context (400), a full queue (503) and a key past its rate (429) reach the caller of each of these with the server's
words and its status, but for the case of CrewAI above. Most of them try a 429 or a 503 again by themselves, a few times, before they say it.

## Gateways: LiteLLM

[LiteLLM](https://docs.litellm.ai)'s proxy puts many models behind one address. Glyd is an `openai/` model in its settings, `config.yaml`:

```yaml
model_list:
  - model_name: glyd
    litellm_params:
      model: openai/glyd
      api_base: http://127.0.0.1:8000/v1
      api_key: os.environ/GLYD_API_KEY   # or none, where the server has no key
```

```sh
pip install 'litellm[proxy]'
export LITELLM_MASTER_KEY=sk-...          # a key you make: the proxy does not start without one
export LITELLM_LOCAL_MODEL_COST_MAP=True  # its table of prices is not fetched from the Internet
litellm --config config.yaml --host 127.0.0.1 --port 4000 --telemetry False
```

Programs then use `http://127.0.0.1:4000/v1` and the proxy's key. Chats, streams, tool calls, JSON schemas, token counts and embeddings (an entry of its own, for a
server of an embedding model) come through as the server gives them, and its errors with their status and words after LiteLLM's own.

## A coding agent: glyd code

```sh
cd my-project
glyd code
```

opens **Glyd Code**, a coding agent for the terminal, in this folder and already working on a model that runs on this computer. `glyd code qwen3.8:27b` names
the model; with no name `glyd code` finds one (below).

Glyd Code is based on [OpenCode](https://opencode.ai) (MIT). It is not made by or affiliated with the OpenCode team. It is their program at a fixed version
with changes of ours, all of them in the folder [`code/`](https://github.com/surya-koritala/Glyd/tree/main/code): our name and colours, what Glyd says of the
model, folders of its own, and no call to a server that you did not set up.

The releases up to v0.43.0 do not have it.

- **The program.** It is not part of Glyd's own download. The first `glyd code` says how large it is and asks once; it then downloads the one that belongs to
  this version of Glyd, and checks it as `glyd update` checks a release. `glyd update --glyd-code` does the same with no question. `glyd code --remove` takes it
  away, and leaves your settings and conversations. Its licences are beside it (`LICENSES.txt`). It has no certificate from Apple or Microsoft yet, so a copy that you
  download by hand in a browser may be stopped at its first start: [Unsigned downloads](install.md#unsigned-downloads) says how to go on.
- **The model.** Where a `glyd serve` or the background service runs here already, its model is used. Else the model you name is loaded (and downloaded first,
  where it is not here), and let go when Glyd Code ends, or is killed. The first line says which model answers, at which level, and with how much context; the
  panel beside the conversation says it too, with the memory the model holds. Where `glyd code` itself is killed, Glyd Code and what it started end with it.
- **With the background service.** Glyd Code shares one copy of the model with your other apps. The model gets the same chat length as in a service of Glyd Code's own, and stays in memory
  while a window is open. Where the background service stops in the meantime, the window starts a service of its own and goes on there, which takes as long as the model needs to load; Glyd Code
  asks again for an answer that was cut off. When you turn the background service on from Glyd Code itself, under *Health* or to connect an app, the window goes over to it: the answer that is
  being written is finished first, then the model loads once more, and there is one copy of it again. Where more than one window is open, they keep the copy that they share until you have
  closed them all, and a window that you opened with `--context` keeps its own until you close it. If the model can't be loaded there, the window keeps its own copy and says why. Glyd Code opens
  on a service of its own where the background service is another version of Glyd, and says so.
- **With no name,** `glyd code` opens on the model it worked on last. The first time it lists those on this computer that call tools and fit it, the one that suits
  an agent best first, and asks which. Where there is none, it offers the largest recent model of Glyd's catalog that runs well here and comes within an hour
  over a line of 100 Mbit/s, and says its name, its licence, how large the download is and about how long it takes over such a line. It asks as soon as that one is
  known, and looks at the others meanwhile: `m` lists them, each with its size and how it runs here. A model runs well where the
  plan of `glyd fit` has a working pace for it with 32,768 tokens of context, wherever its weights are. It is offered at the highest level that the plan has such a
  pace for, which its name says: at a higher one, some of its experts may have to be copied to the card as they are needed, and the plan has no speed for that.
  For a Mac the plan has no speed at all: there a model runs well where what it reads for a token is little beside what the memory of the Mac's chip brings in a second.
  Nothing is downloaded before you say yes.
- **Part of a model in the computer's memory.** A model with experts can keep some of them there. Where the plan keeps a working pace all the same, `glyd code`
  loads it so, and says it with the speed that is planned. The plan is made again as the model loads: where it does not keep that pace any more, or
  whole layers would be there, the model is not loaded, and the screen says why. `GLYD_DEGRADE=yes` takes every such step, and `GLYD_DEGRADE=no` none.
- **A model of your own folder.** A model is a path only where it is written as one: `glyd code ./NAME`, `../NAME`, `~/models/NAME` or a whole path. Any other
  word is a model's name, whatever folders are here.
- **More than one window.** A second `glyd code`, in another folder or terminal, works on the model that the first one loaded. It stays until the last of them is
  closed. A window opened with `--context N` has a server of its own.
- **How long, and for how many.** A model that `glyd code` loads answers two requests at once and stays until its room is needed, unless your settings say otherwise
  (`users`, `keep_alive`).
- **Another model.** `ctrl+p`, then *Switch model*, lists every model of this computer that calls tools. Choosing one loads it, which the screen says while it lasts.
  Where a `glyd serve` of yours answers, its one model is the list.
- **One that is not here yet.** The same list ends with *To download*: the recent models of Glyd's catalog that this computer runs and that are not here, each with
  the size of its download. Choosing one says its licence, where it runs, where it is kept and about how long it takes, and asks. The screen then shows how far
  the download is, and the model is loaded when it is here. A download that you stop is kept as far as it came, and goes on from there the next time.
  On the page the same list is under *Get more models for this computer*, at the foot of the list of models, and in *Settings*, *Glyd*.
- **No room for it.** Where another model of yours holds the memory, `glyd code` says which one, how much it holds and what lets go of it, and offers to work on that
  one instead.
- **A command that takes long.** While the agent waits for a command, Glyd Code says which one and for how long: "Running node visual.mjs, 2:10", at the foot of the conversation in the terminal
  and above the message box on the page. The model isn't writing during that time. In the terminal `ctrl+x k` stops that command, on the page a button does, and the agent goes on with what the
  command had said. `ctrl+b` leaves the command running and lets the agent go on beside it.
- **When the engine stops.** The panel beside the conversation says so. Your next message loads the model again; where a `glyd serve` of yours has ended, start it
  again.
- **Context.** An agent's instructions and tools are thousands of tokens before your first word. `glyd code` asks for 65,536 tokens where the model holds
  them at the same level. `--context N` sets it. Before the window is full, the history so far is shortened to a summary, and what is not in the summary is
  forgotten: with 32,768 tokens that comes after a few files. With fewer than 65,536 the first line and the panel beside the conversation say so. A project whose
  instructions are long (`AGENTS.md`, or `CLAUDE.md` where there is none, above about 96 KiB with your own) gets a longer one by itself, where the model holds it at
  the same level, and a line says so. A length that you chose, with `--context` or in the settings, stays.
- **Many chats in less memory.** *Compress chat memory*, under *Memory and graphics cards* in Glyd's own settings below, keeps what the model holds of its chats in 12 bits a value and not
  16, with every value as it was. It is worth it with many people at once: with 16 of them it can be about a fifth less memory. For one request at a time it saves nothing, and for two
  very little, for room is set aside for values that do not compress. While it is on the model does not draft, so it is off unless you turn it on. The setting says what it saves with your
  model as it is set, or why it is not for that model. `glyd serve MODEL --kv lossless` and `kv = "lossless"` in the config file do the same, and `glyd fit MODEL
  --users N --kv lossless` shows the plan with it.
- **What can leave this computer.** By itself, nothing: there is no check for updates, no report of use, no hosted model, no sharing of conversations. A provider,
  a tool server or a plugin that you add is asked when you use it, and so is a page your model fetches or a search you have allowed. The list of providers to connect
  (`/connect`, and Providers in the page's settings) has those alone that you have set up, by naming them in the settings below.
- **Where your words go.** What you write goes to Glyd's model, and to another provider only when you chose it: in `/models`, or for an agent in your own settings
  (`~/.config/glyd/code/opencode.json`). An agent or a command that a project brings works on the chat's model. Where the project names another provider's model for an agent,
  the chat says so in a line when the model calls that agent. With a project whose settings turn Glyd off, or change the way to its model, nothing is sent, and Glyd Code says why.
  A provider that the project brings has "(this project's)" after its name in `/models`. When a chat is to work with one of its models, a window asks you
  first: it says which provider and model it is, that the project brings it, and the address that it goes to. No rule in any settings answers that window, and
  `--auto` does not either. With a no nothing is sent: in the terminal your question is in the prompt again, and on the page "Undo" below it puts it back.
  `glyd code -- run`, where nobody answers, sends nothing there. You are asked once in each chat for each address, so a model or a level of thinking that goes
  elsewhere asks again, and so does everything after Glyd Code was started anew. The agent cannot choose such a model by its own doing. It works with
  `openai-compatible` or `anthropic-compatible`, which take nothing by themselves. A provider that needs a key of yours, or works with another package, stands
  in your own settings, `~/.config/glyd/code/opencode.json`. When you choose a model of one that only the project names, Glyd Code says which key it asks for
  and shows the lines to put there. They set where your key goes: put them there only if you know where they lead. They look like this:

  ```json
  {
    "providers": {
      "corp": {
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": { "baseURL": "https://models.corp.example/v1", "apiKey": "{env:CORP_KEY}" }
      }
    }
  }
  ```

  The project can go on naming the models of that provider.
- **Thinking.** `/variants` in the agent lists what the model's own chat template can do: `none` and `thinking` where it has a switch, `low`, `medium` and `high`
  where it takes how much. With thinking on, a model thinks before it edits, and answers take longer; which setting suits a task depends on the model. A session
  begins as the model's template has it. Choose it before a long chat: some templates write the choice at the very start, and another choice then has the model read the whole chat again.
- **Glyd's own settings.** `/glyd` in the terminal (or `/settings`, *Glyd*), and *Settings*, *Glyd* on the page, begin with what everybody uses: *Find the best settings for this computer*,
  the model, its quality (the level), its chat length (the context), thinking and the token speed. Below them, under *All settings*, is everything else that the config file can
  say, in groups: answers, memory and graphics cards, several people at once, images and audio, network and security, log and updates, and other apps. A search finds each of
  them. Each says what it does and when to change it, which value holds, where that comes from, what the default is, and the flag that sets the same.
  Before a change is saved, Glyd looks whether it fits this computer: one that does not is refused, with the reason and the nearest that does. Where the model has to load again, you are
  asked first, and it is loaded once the reply that is being written has ended, unless you say now. What lets others do more, or keeps what people write, says so and asks. What you
  change is kept in Glyd's settings file ([the config file](https://github.com/surya-koritala/Glyd/blob/main/docs/config.md)), whose comments and order stay as they are; *Reset to
  default* takes one out again, and *Reset all to default* all of them, once you have said yes. A value that a flag or a variable gave when Glyd was started is shown as such, and
  cannot be changed there. One that was saved and that the model can't run with any more, such as a chat template whose file is gone, doesn't keep Glyd Code from
  opening: it is left out, and a line says which one and why. `glyd config set KEY VALUE`, with `--model NAME` for one model, does the same in a terminal, and has the few that are for a data centre's server too.
- **Your models.** On the same screen: every model of this computer with what it takes on the disk and whether it is in memory. One can be loaded, unloaded, always kept loaded, or
  removed, which says first how much room that frees and asks. *Find a model by name* takes a name (`ORG/NAME`) or the address of a page on Hugging Face; Glyd looks whether it runs
  here, how, and how large the download is, and downloads it when you say so. *Make your own* gives a model that is here another name, with words that it is told each time, how
  freely it writes, or a LoRA adapter; `glyd create` makes the same from a file.
- **Connect your apps.** On the same screen: the apps from the top of this page that Glyd finds on this computer, and whether they use your models already. *Connect* shows the lines that go into the app's
  own settings file, and writes them when you say yes; *Copy* takes the command that starts it, ready to paste in a terminal; *Test* has the model use a tool the way that app asks for it; *Disconnect* gives the file back as it was. An app keeps working when you
  close Glyd Code, because it uses Glyd's background service: where that isn't set up yet, it's asked about first. An app that was set up for another port, model or chat length says
  that it needs an update. Apps whose settings Glyd doesn't change have their lines to copy.
- **Tool servers (MCP).** There too: *Add a tool server* takes the command that starts one, or its address, and shows the whole of it with what it can do before anything starts. You can add it turned
  off, turn it on and off, and remove it. They're kept in `~/.config/glyd/code/opencode.json`, as plain text with the values you enter for them. `/mcps` shows how each is doing.
- **What asks you about these settings.** Glyd Code asks you each time, with `--auto` and after *Allow always* too, before one of its tools edits a file in
  `~/.config/glyd` (or the settings file that `GLYD_CONFIG` names), and before a shell command whose words name that folder, that file or `glyd config set`, or cannot
  be judged; what a script does that a command starts is not seen. So Glyd also keeps your settings file as you last had it on this screen, and where another program
  has changed it, or Glyd has not seen it before, it shows you what is new, line by line, and asks whether that is yours: at the start of `glyd code`, before it
  reads the file, and within a few seconds while it is open. You are asked once, also after an edit of your own by hand or a `glyd config set`; `glyd config keep`
  asks the same without opening Glyd Code. A session with nobody at a terminal, as in a script, does not ask: it goes on with the file as it is and says so in one
  line. This tells you of a change and does not make one impossible: the agent's commands, and the plugins you add, run as your own account. `glyd serve` and
  `glyd service` read the file as it is.
- **Tokens per second.** While the model writes, its speed runs beside the answer, thinking included; the line under a finished answer keeps it, and the side panel shows the last
  one. It counts from the first token to the last, without the wait before it and without the time a tool runs. Where it cannot be told, as with several answers at once, there is none.
  *Show token speed*, in Glyd's own settings, turns it off.
- **Which servers are used.** An agent runs the commands its model asks for, so each of its requests goes to a server that has proved, for that request, that it
  was started by your own account. Where the server has ended, Glyd Code says so and nothing is sent.
- **Web pages.** The model reads one as clean text, which takes far less of its window than the page's code. Reading a page follows the rules you set
  for it. Where a page sends the reader on to another site, that site is asked about like a page of its own; where one from the internet leads to your own computer or network, you
  are always asked. A name that leads to your own network, such as a company's wiki, is asked about once for its site, and the question says where it leads; a rule that names the
  site decides without asking. A script that fetches an address goes by the same.
- **Scripts of the agent** may use Glyd Code itself, for example to open another conversation or to plan work for later. You are asked each time a script wants to start,
  change or answer something, or to read what may have a key or another conversation in it, whatever your rules allow. A conversation that a script opens may do no more than
  the one it came from. Glyd's settings, an answer to such a question, new tool servers, plugins and sign-ins are out of its reach. Having a hosted model that you set up
  write something follows your own rules alone, and costs what that model costs.
- **Its settings** are in `~/.config/glyd/code`, its conversations in `~/.local/share/glyd/code`. An OpenCode that you have installed is not touched, and touches
  nothing of it. Where a new version changes the file that the conversations are in, it is copied beside itself first, once, and the terminal says where. A project's own `opencode.json` and `.opencode` folder are read, as OpenCode reads them.
- **Its own words** follow `--`: `glyd code MODEL -- --auto`, `glyd code MODEL -- run "TASK"` for one task with no screen, `glyd code -- mcp list`. Words that would
  replace the model, the server or the folder are refused before anything is loaded.
- **In the browser.** `glyd code MODEL --web` opens the same agent on a page in your browser, with the same folder, model and conversations. The page is on this
  computer alone, at an address of its own on a free port, behind a password made for that start. The link that opens it signs you in once, within five minutes, so
  there is nothing to log in to. The browser is told to refuse every address but the page's own. Ctrl-C in the terminal ends it.
- **Going on with a conversation.** When Glyd Code ends, it prints the command that opens the conversation again, such as `glyd code MODEL -- --session ID`.
  Another day, or after a restart of the computer, `glyd code -- --continue` opens the last one of this folder, and `/sessions` in the agent lists them all.
- **Not in it.** OpenCode can also drive Claude Code through Anthropic's Claude Agent SDK. The licence of that SDK does not let us pass it on, so this part is
  left out.

`--dir FOLDER` works in another folder.

### With an OpenCode of your own

Where you say no to the download and [OpenCode](https://opencode.ai) 2 or later is installed here, `glyd code` opens that instead, now and from then on. It does the same
where nobody is there to ask. `--web` then opens OpenCode's own page.

Glyd's settings are given to that one start of OpenCode, in its environment. No file of yours is changed, and your other providers stay in its list of models. Its
free cloud models are hidden for that start. When it ends, `glyd code` prints the command that goes on with the conversation on Glyd's model. (OpenCode's own line
for it, `opencode -s ID`, opens it with your own settings.) Another server that you trust can be put in OpenCode's own settings: `glyd connect opencode` prints them.

## Coding agents

An agent sends its instructions and every tool's schema with each request: Claude Code's are about 11,800 tokens before the task's first word, so start
the server with room for them and the work (`glyd serve MODEL --context 65536`). Each agent below was run against a server through a task that takes
tool calls; the model's words decide how well it works, so give it a model that calls tools.

**Claude Code.** `ANTHROPIC_BASE_URL=http://127.0.0.1:8000 ANTHROPIC_API_KEY=none claude`. Add `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` so that it
does not call its maker's other services. It takes the context of a model it does not know for 1M tokens: `CLAUDE_CODE_MAX_CONTEXT_TOKENS` gives it the server's
`--context`, and `glyd connect claude` prints it, so that a long session is shortened in time. `claude -p "TASK" --allowedTools Read Write` runs one task without asking.
Before its system prompt Claude Code writes a line for its own provider, `x-anthropic-billing-header:` and a list of `cc_NAME=VALUE;`, which is another in each
session. The server leaves out exactly this line, and only where it stands at the very start of the system prompt, so that a new session finds the instructions
and tools of the last one already read. No other word of a prompt is changed for this: a line that is not of this form is read as it was sent.
What Claude Code says of its surroundings (the folder, the shell, the date) comes as a system message behind your first words, and is read there; a model whose
chat template takes a system message only at the start reads it at the end of your turn.

To keep Claude Code's own model and give it yours as tools: `claude mcp add glyd -- glyd mcp` ([Glyd as a tool server](mcp.md)).

**Continue** (its editor extension and its command line `cn`, `npm i -g @continuedev/cli`). Both read `~/.continue/config.yaml`, which `glyd connect continue`
prints; `cn` called its tools with those settings as they are. `cn -p "TASK" --auto` runs one task with its tools allowed; each session is kept in
`~/.continue/sessions/`.

**OpenCode** (`curl -fsSL https://opencode.ai/v2/install | bash`). `glyd code` opens it with nothing to set up (above); `glyd connect opencode` prints the
settings for `~/.config/opencode/opencode.json`, for a session you start yourself. `opencode run --standalone --auto "TASK"` runs one task with its tools allowed.

**Codex CLI** (`npm i -g @openai/codex`). `glyd connect codex --write` makes a profile of its own, `~/.codex/glyd.config.toml`, and `codex --profile glyd` starts on it;
your own `config.toml` is left as it is. It talks to the Responses API. Its search of the web is OpenAI's and runs on their servers, so the profile turns it off.
`codex exec --profile glyd "TASK"` runs one task.

**Qwen Code** (`npm i -g @qwen-code/qwen-code`), **Kilo Code** (`npm i -g @kilocode/cli`), **Pi** (`npm i -g @earendil-works/pi-coding-agent`) and **Goose**: `glyd connect TOOL --write`,
then the line it prints. For one task without questions: `qwen -y "TASK"`, `kilo run --auto "TASK"`, `pi -p "TASK"`, and `goose run --with-builtin developer -t "TASK"` with
`GOOSE_MODE=auto`.

**Cline** (`npm i -g cline`). `glyd connect cline` prints the `cline auth` line that puts the server into its settings. `cline "TASK"` runs one task; in a folder it has not been
told to trust it needs `CLINE_TRUST_WORKSPACE=1`.

**aider** (`aider-chat`). It takes the server from two variables and edits the files you name; `--test-cmd "CMD" --auto-test` has it run your tests after each edit. It shortens the history of a model that it does not know early, with a
request of its own each time: the line that `glyd connect aider` prints has `--max-chat-history-tokens` for the server's context.

**Hermes Agent** (`pip install hermes-agent`, Python 3.11 to 3.13, in a virtual environment of its own: it pins its packages). `glyd connect hermes` prints its
`~/.hermes/config.yaml`, with the server as a custom provider. `context_length` there is the server's `--context`. `max_tokens` is set too: without it Hermes asks for the whole
context as its reply, and the server refuses a request whose prompt and reply cannot both fit ("Context length exceeded" in Hermes's words). `hermes chat -q "TASK" -Q -t file`
runs one task with its file tools. At its first run it downloads a command scanner of its own into `~/.hermes/bin`.

**Reasoning efforts.** A client may send any of OpenAI's efforts (`reasoning_effort`, or the Responses API's `reasoning.effort`) to a model whose template
takes others: the server gives each the nearest the template takes (Qwen4's takes `low`, `high` and `xhigh`: `none` and `minimal` are thinking off, `medium`
is `high`, `max` is `xhigh`). `--reasoning-effort-map` changes it effort by effort (the API reference, The chat template's arguments).

## What works

Each row is the newest run of a tool at that task: its version, the day, and whether it passed. The tables are made from the lines that the checks wrote, and each day leads to
them. All ran on Linux, against `glyd serve` with a context of 65,536 tokens. Another version of a tool, or another model, may behave otherwise.

**Mends a project.** The agent is given a small project whose tests fail for two faults in two files. It has to run the tests, find the faults, mend them and run the
tests again until they pass; a check then runs the tests itself and sees that the agent left them as they were, and ran them itself.

<!-- made by cargo xtask tool-tables: agent -->

| Tool | Version | Ran on | Set up with | Passed |
| :--- | :--- | :--- | :--- | :--- |
| Codex CLI | 0.180.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect codex --write` | yes |
| Cline | 3.0.77 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect cline` | yes |
| Qwen Code | 0.34.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect qwen-code --write` | yes |
| Kilo Code | 7.11.3 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect kilo --write` | yes |
| OpenCode | 2.6.7 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect opencode --write` | yes |
| Pi | 1.12.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect pi --write` | yes |
| Goose | 1.64.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect goose --write` | yes |
| Hermes Agent | 0.19.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect hermes --write` | yes |
| aider | 0.86.2 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect aider` | yes |
| mini-swe-agent | 3.1.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | its own settings, for an OpenAI base URL | yes |
| gptme | 0.41.1 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | its own settings, for an OpenAI base URL | yes |
| Mistral Vibe | 3.2.9 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | its own settings, for an OpenAI base URL | yes |
| Continue (cn) | 1.5.47 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect continue --write` | no |
| OpenHands (command line) | 1.16.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | its own settings, for an OpenAI base URL | no |

<!-- end -->

**Chats.** Two turns, with streaming; the second asks for what the first one said.

<!-- made by cargo xtask tool-tables: chat -->

| Tool | Version | Ran on | Set up with | Passed |
| :--- | :--- | :--- | :--- | :--- |
| Open WebUI, the Ollama connection | 0.13.4 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect open-webui` | yes |
| Open WebUI, the OpenAI connection | 0.13.4 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | `glyd connect open-webui` | yes |
| AnythingLLM | 1.21.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | its own settings, for an OpenAI base URL | yes |
| llm | 0.38 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/tools-2026-12-29) | its own settings, for an OpenAI base URL | yes |

<!-- end -->

## Coding agents at a longer task

One task for every agent, on a card of 16 GB: a project of eight small files whose test stops at the first of seven faults, each behind the last, and at a function that is still to
be written. The agent runs the test, mends the source and goes on until it passes, with nobody to ask; it may be told twice to go on. A check then runs the test itself, and sees
that the agent ran it and left it as it was.

A cell has the requests it took and the share of its prompts, after the first, that the server had in its cache, on a dense model and on a mixture of experts; the last column is
that share for one more question in the same session, taken up again by a new start of the agent.

<!-- made by cargo xtask tool-tables: long -->

| Agent | Version | Ran on | Dense | Mixture of experts | Taken up again (dense, experts) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| OpenCode | 2.7.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 23, 96% | 27, 96% | 0%, 28% |
| Cline | 3.0.77 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 40, 98% | 32, 97% | -, - |
| OpenHands | 1.16.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 26, 98% | 34, 93% | 99%, 94% |
| Goose | 1.64.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 30, 98% | 37, 99% | 0%, 24% |
| Codex CLI | 0.180.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 24, 97% | 36, 92% | 99%, 92% |
| aider | 0.86.2 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 14, 14% | 4, 0% | 22%, 0% |
| Claude Code | 2.1.358 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 28, 98% | 27, 93% | 99%, 96% |
| Continue (cn) | 1.5.47 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 28, 86% | 36, 84% | 2%, 0% |
| Hermes Agent | 0.19.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 32, 98% | 46, 95% | 78%, 87% |
| Qwen Code | 0.34.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | 26, 98% | 44, 95% | 0%, 68% |
| Kilo Code | 7.11.3 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | not run | 26, 99% | -, 60% |
| Pi | 1.12.0 | [2026-12-29](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) | not run | 46, 98% | -, 0% |

<!-- end -->

Whether a session that is taken up again is found depends on the agent and the model. Some agents send the model's earlier thoughts back with each turn, and these models' templates
leave them out once a new question comes, so the prompt changes from there on. aider sends its files anew in each request. Cline 3.0.77 takes a session up again in a terminal's
window alone, so it was not asked. OpenHands was installed from its own release: from PyPI, 1.16.0 does not start, since `authlib`, which it imports, is not installed with it.

The [record](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/agents-2026-12-29) has every run, prompt by prompt. To run it on your model:
`tests/clients/agents_check.sh http://127.0.0.1:8000 --glyd "$(command -v glyd)" --only opencode,codex`, against a server started with `GLYD_ENGINE_CACHED_USAGE=1`, on Linux with
Docker.

## What is checked

The clients are checked in [tests/clients/](https://github.com/surya-koritala/Glyd/tree/main/tests/clients): `run.sh URL [KEY]`
runs the OpenAI, Anthropic, Ollama, LangChain and Open Responses checks, each with the newest release of its library, against a
running server; `agents_check.sh URL --glyd PATH` runs twelve coding agents, each in a throwaway environment, through the longer task above; `openwebui_check.py URL --tools` checks an Open WebUI container, a tool of its own
called through each of its connections. `run.sh`'s checks and Open WebUI's ran against Qwen4-35B-A3B at wren on a 24 GB card on 2026-12-10
([the record](https://github.com/surya-koritala/Glyd/tree/main/benchmarks/gpu/m3-verification-2026-12-10/clients)). Open WebUI runs a tool and asks for the
reply in a chat of its own page; to a caller of its API it hands the model's call, which is what the check sees.

A tool that is not here: [how to add its check](https://github.com/surya-koritala/Glyd/blob/main/tests/clients/README.md). A tool that does not work:
[tell us what it sent and what it got](https://github.com/surya-koritala/Glyd/issues/new?template=tool_bug.yml).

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

