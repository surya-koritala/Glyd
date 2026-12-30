# Glyd as a tool server

This is new. Its tools were called from the MCP Inspector on Linux; no picture has been sent through `ask` and no vectors made through `embed` with a real model yet.

`glyd mcp` gives a coding agent or a desktop app the models of this computer as tools. The agent keeps its own model and calls yours for a part of the work:
a summary of a long log, a second opinion, vectors for a search. It speaks the Model Context Protocol (MCP) on its standard input and output. The agent starts
it and ends it; no port is opened.

(The other way round, tools that *Glyd's* models may call, is [Tools the server runs](server-tools.md).)

## Set it up

Have a model running: `glyd serve MODEL`, or the [background service](service.md). Then tell the agent.

**Claude Code:**

```sh
claude mcp add glyd -- glyd mcp
```

**Programs that read a JSON file of tool servers** take this entry, in the file their own documentation names:

```json
{
  "mcpServers": {
    "glyd": { "command": "glyd", "args": ["mcp"] }
  }
}
```

A program that is not started from your shell may not find `glyd`: give the whole path (`command -v glyd` prints it; on Windows, `where glyd`).

Where your server has an API key, `glyd mcp` needs it in `GLYD_API_KEY`, in the environment the agent starts it with (`claude mcp add -e GLYD_API_KEY=KEY glyd -- glyd mcp`,
or an `"env"` object in the JSON entry).

Most clients start a tool server with only a few of your variables. If you keep your models in another place with `HF_HOME`, give it there in the same way; without it
`models` lists none of them and `plan` says that a model is not downloaded.

## The tools

| Tool | What it does | Arguments |
| :--- | :--- | :--- |
| `models` | lists the models on this computer, and those that run with their context | none |
| `ask` | one prompt, one answer; no conversation is kept | `prompt`, `system`, `model`, `max_tokens` (2,048), `think` |
| `embed` | a vector for each text, from an embedding model | `texts` (up to 64), `model`, `dimensions` |
| `plan` | how a downloaded model would run here: level, memory, context, whether it fits (`glyd fit`) | `model`, `context`, `users` |
| `start` | loads a model through the background service; only with `--allow-start` | `model` |
| `stop` | unloads one from the background service; only with `--allow-start` | `model` |

Without `model`, `ask` and `embed` take the first running model that can do it. The answer of `ask` leaves the model's thinking out, and half of
`max_tokens` is the most it may think.

## What you allow

- **`--allow-start`**: the agent may load and unload models of the background service. `ask` and `embed` then load a model that is not in memory, and a load can put
  an idle model out. Without it, a model that is not running is an answer that says how you start it.
- **`--images FOLDER`**: `ask` takes an `image`, a PNG or JPEG file of up to 10 MiB in that folder or one below it, for a model that reads images: its path from the folder, or its full one. A link in the folder is not followed. Without the flag no file is read.

```sh
claude mcp add glyd -- glyd mcp --allow-start --images ~/Pictures/for-the-agent
```

Each tool says in the protocol's own terms whether it only reads or changes something, so that a client can ask you first.

## Good to know

- Nothing is downloaded. For a model that is not here, the tool answers with the command you can run (`glyd pull MODEL`).
- It uses only servers of your own account on this computer: ports 8000 to 8020, and the background service (`--port N` where it is on another; `GLYD_SERVICE=0`
  leaves it out).
- A call that takes long tells its progress, where the client asks for that, and ends when the client cancels it. A load that was begun goes on in the background service.
- An answer may take 10 minutes, vectors and a plan 2, and anything with a load 30. At most 16 calls run at once. A call takes up to 1 MiB of text.
- It speaks version 2026-07-28 of the protocol, and those from 2024-11-05 to 2025-11-25.
