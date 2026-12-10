# The clients against a real model: Qwen4-35B-A3B at wren on an L4 (#282, 2026-12-10)

What #282 had left: the client checks of `tests/clients/` against a real model rather than the GPU job's random one; Hermes run end to end with a tool
call at 64K of context, with its setup note; a session with Continue recorded with a tool call; and the M3 gate's clients (Claude Code, Continue, Open
WebUI) through tool-call checks, each a script in the tree. With them, the forced-call checks at seeds 1 to 40 against the job's random model (#833).

**Result.**
- **Claude Code, Continue and Hermes Agent** each did the task (read `notes.txt`, write its code word alone into `answer.txt`, say it) through two tool
  calls, Read and Write, every time it was given: `tests/clients/agents_check.sh` 3 of 3 (the last session, the scripts as committed). Claude Code
  (2.1.337, the Anthropic API) sent its instructions and 22 tools, about 11,800 tokens a request, and finished in 3 turns and 53 s. Continue's
  command line `cn` (1.5.47, the OpenAI API) did it with the settings `glyd connect continue` prints and also with `capabilities: [tool_use]` added.
  Hermes Agent (0.19.0, the OpenAI API, 65,536 tokens of context) did it once its output budget was set (`max_tokens: 8192`): without it, it asked
  for the whole context as its reply, the server refused the request as longer than the context, and Hermes stopped with "Context length exceeded".
- **The recorded sessions** are in `sessions/`: Claude Code's stream (`claude-code.jsonl`), Continue's own record of its session
  (`continue-session.json`: the Read and the Write with their arguments and results), Hermes's log of its turns and tools (`hermes-agent.log`).
- **Open WebUI** (0.14.0): the model listed through both connections (the OpenAI connection's under a prefix: both list it under the same name, and
  Open WebUI shows a name once), a chat through each, a stream, and a tool of its own (a Python function in its Tools workspace) called by the model
  through each connection. Open WebUI runs the tool and asks for the reply only in a chat of its own page; to a caller of its API it hands the model's
  call, so the check holds the call, not the reply after it.
- **The client matrix** (`run.sh`): Anthropic 8 of 8, Ollama 10 of 10, LangChain 9 of 9. OpenAI 10 of 15 and the Responses checks refused at first:
  OpenAI's effort `minimal` (and `none`, `medium`) is refused by the release's own template, which takes `off`, `low`, `high`, `xhigh` (#1005). With
  the server given a table from the one to the other (`--reasoning-effort-map`), OpenAI 15 of 15 and Open Responses 6 of 6.
- **`tiny_check.py` against the release** (the GPU job's checks, written for a random model): 17 of 21. Two are the same effort refusal (#1005); one is
  the check's own (`anthropic_errors` sends 5,000 words to be refused as past a 4,096-token context; this server has 65,536); one is LlamaIndex's
  streamed agent, whose forced call's arguments, as LlamaIndex joined them from the stream, are not JSON (#1006). The same call read with the OpenAI SDK
  is well formed (`probe_stream.py`); LlamaIndex not streamed passes.
- **Forced calls held to the tool's `required` keys, seeds 1 to 40** (`seeds40.sh`, the random model of the GPU job): 320 of 320 checks passed, eight
  forced-call checks a seed (OpenAI, Responses, Anthropic, LangChain, the Agents SDK on chat and on Responses, LlamaIndex plain and streamed). The real
  model's forced calls passed the same validation in the matrix (`openai_forced_tool_calls_are_valid`, `anthropic_forced_tool_use_is_valid`,
  `langchain_chat_models_and_forced_tools`, both Agents SDK and LlamaIndex not streamed): `get_weather({'city': 'Paris', 'days': 1})`.

Machine: AWS g6.2xlarge, one NVIDIA L4 (23,034 MiB, sm_89), 30 GiB of RAM, 8 vCPU; the GPU job's image (`nvidia/cuda:13.0.3-devel-ubuntu24.04`), every
server under the machine's GPU queue. Engine: main at 4d754dad (v0.39.0 and what merged since), built as the GPU job builds it. Model:
`Qwen/Qwen4-35B-A3B` (released 2026-12-03, revision c93e56b8, 113.7 GB downloaded in 17 min), served at wren: 65,536 tokens of context for each of
2 users, 16.3 GiB of weights on the GPU in the plan (15.7 GiB loaded), 219 of 256 experts a layer on the GPU and all 16.9 GiB of them in the computer's
memory. The first start packed wren's experts once (18.2 GB) and was ready in 13 min 39 s; the later three read them and were ready in 3 min 7 s to
3 min 9 s. Date: 2026-12-10, 10:15 to 13:13 UTC. The clients ran on the same machine, each in a container (`node:22-slim`, the newest npm releases)
or a virtual environment (PyPI's newest), made for the run and deleted after it; nothing was installed on the machine.

    glyd-engine serve Qwen/Qwen4-35B-A3B:wren --context 65536 --users 2 --yes [--reasoning-effort-map '{"none":{"enable_thinking":false},"minimal":{"enable_thinking":false},"medium":"high"}']
    tests/clients/run.sh URL;  python3 tests/clients/tiny_check.py URL
    tests/clients/agents_check.sh URL --out DIR
    python3 tests/clients/openwebui_check.py http://127.0.0.1:3000 --tools   (Open WebUI as `glyd connect open-webui` prints it)

## The sessions, in order

| session (`scripts/`) | ran | outputs |
| :--- | :--- | :--- |
| `seeds40.sh`: the random model, seeds 1 to 40, four at a time | 10:22 to 10:26 | `seeds40.txt`: 40 lines, every check PASS |
| `matrix.sh`: `run.sh` and `tiny_check.py`, no effort table | 10:33 to 10:48 (13 min of it the first start) | `matrix-full.txt` |
| `all.sh`: with the effort table, OpenAI and Open Responses again, the three agents, Open WebUI, `probe_stream.py` | 10:49 to 10:56 | `all-full.txt`: Claude Code and Continue PASS; Hermes refused (its budget); Open WebUI's OpenAI connection unlisted (one name) |
| `rest.sh`: Hermes with `max_tokens`, Open WebUI with the prefix | 13:01 to 13:06 | `rest-full.txt`: Hermes did the task (its check then counted calls in the wrong file, since fixed) |
| `final.sh`: the scripts as committed, then Continue with `glyd connect`'s settings | 13:06 to 13:13 | `final-full.txt`: agents 3 of 3, Open WebUI 6 of 6, Continue with the printed settings wrote the word |

`session.sh` starts and stops each server. The task's code word is made for each run of `agents_check.sh`.

## What it does not say

- One model at one level. A client's success is the model's as much as the server's: these say the server carries each client's requests, tools and
  calls; not that every model calls tools as well.
- Each agent ran one short task once a session. No long agent session, no context near 65,536 tokens, no several agents at once.
- Open WebUI's own run of a tool (its page's chat) was not driven; only the call it hands an API caller.
- Claude Code was run with `--allowedTools Read Write` and Hermes with its file tools (`-t file`); their other tools (a shell, the web) were not given.
- The speed of any of it: speed is #840's.
