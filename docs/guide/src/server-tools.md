# Tools the server runs

This is new, and off by default: with no `[mcp]` section in the config file the server runs no tool, and nothing changes.

A model asks for a tool by writing a call. As a rule the client runs it and sends the result back in a second request. Glyd can do that part itself for
tools that you, who run the server, have listed: it runs the call, gives the model the result, and lets the model go on, all inside the one request. The
client gets the finished answer. The tools come from tool servers that speak the Model Context Protocol (MCP).

## Set it up

Put the tool servers into the [config file](config.md):

```toml
[mcp.servers.files]
command = "mcp-server-filesystem"      # a program that speaks MCP on its standard input and output
args = ["/srv/docs"]
tools = ["list_directory", "read_text_file"] # the tools the model may call

[mcp.servers.tickets]
url = "https://tickets.example.com/mcp" # or a server that speaks MCP over HTTP
token_env = "TICKETS_TOKEN"            # the variable that holds its token
tools = ["find"]
```

(`mcp-server-filesystem` is a published program: `npm install -g @modelcontextprotocol/server-filesystem`.) Then start the server as always. It says what it found:

```
glyd: tool server files: 2 of its 18 tools are offered to the model (read_text_file, list_directory)
```

A server with no `tools` offers none, and its line names the tools it has, so you can start without them and pick. `tools = ["*"]` allows every tool of a
server, those it gains later too. `glyd service` reads the same section, for every model it serves; each loaded model has its own copy of the programs.

On Windows, a program that is a script needs its whole name (`npx.cmd`, not `npx`).

## Use it

Send a chat as you always do:

```sh
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What do our docs say about backups?"}]
}'
```

The model is told your tools beside any the request brings, under the server's name and the tool's (`files__read_text_file`). The reply is the model's last word, and
`server_tools` beside it lists each call with its arguments and what it gave. In a stream each call is told as it begins and as it ends. A call of a tool the
request brought itself goes back to the client, as without tool servers. `"tool_choice": "none"` turns them off for one request.

This works at `/v1/chat/completions` and `/v1/responses`. The other APIs (`/v1/messages`, Ollama's) are not offered these tools yet. The
[API reference](api.md#tools-the-server-runs) has the fields, the events and the bounds.

## What to know before you turn it on

- **Whoever can send the server a request can have the model call the tools you allow**, with arguments the model writes. Allow the tools you would let any of
  your users use, and prefer servers that only read.
- **The client sees each call and its result.**
- **Everyone who uses the server shares one connection to each tool server.** A tool server that remembers something between calls (an open page, a chosen
  folder) remembers it for all of them. Where several people use the server, allow only tools that keep nothing between calls.
- A request cannot name a program, an address or a server that is not in the file.
- A program is started with exactly the arguments in the file, through no shell. It gets a short list of variables (`PATH`, `HOME`, the language, the folder
  for temporary files) and those you name in `env` and `pass_env`, never Glyd's own keys. It runs as the account that runs Glyd, with that account's rights.
- An HTTP server is asked at the address in the file, and a redirect is not followed.
- On an address that other computers can reach, the server needs an API key to start with tool servers, `--insecure-no-auth` or not.
- What a tool gives back is text to the model. A model can still be swayed by what it reads, so a tool that fetches pages from anywhere and a tool that
  changes something are best not allowed together.
- One request runs at most 16 calls, for 300 seconds, with 256 KiB of results; `max_calls`, `max_seconds` and `max_bytes` in `[mcp]` change that.
- The server's log has a line for each call: the request, the tool, how long it took and how many bytes came back, without the arguments or the result.
