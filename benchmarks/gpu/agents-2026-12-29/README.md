# Coding agents at one task, on a dense model and on a mixture of experts (#1679, 2026-12-29)

[results.jsonl](results.jsonl) has one line for each run of `tests/clients/agents_check.sh`: the agent, its version, the model, the requests it made (`turns`), how often it ran the
test, how many messages it was given (`times_told`: 1 is the task alone), whether it passed, and `prompts`: for each request, the prompt's tokens and how many of them the server found in its cache.

**The server.** `GLYD_ENGINE_CACHED_USAGE=1 glyd serve MODEL --context 65536` on Linux, an RTX 4080 SUPER of 16 GB, one agent at a time; built from main on 2026-12-29.

- Dense: `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`, at the level the server took by itself, penguin (lossless).
- Mixture of experts: `nemotron3.5:30b-a3b:wren`, part of its experts in the computer's memory.

**The task.** A Python project of eight small files (`tests/clients/agent_project.py`) whose one long test stops at the first of seven faults, each behind the last, and at a function
that is still to be written. The agent is told to run the test, mend the source and not the test, and go on until it passes. Each agent had a container, a home folder and a copy of
the project of its own, and nobody to ask. It passes where the test passes afterwards, run by the check; the test file is as it was; and the agent ran the test itself.
An agent that stopped before that was told to go on, in the same session, at most twice.

**The cache.** `cached`: of the tokens of every prompt after the first, the share that was found in the cache. `cached_when_resumed`: the same for one more question, with the session taken up
again by a new start of the agent. The numbers are the server's own (`/metrics`), read between the requests.

- An agent that sends the model's thoughts back with each turn (OpenCode, Cline, Goose, Qwen Code, Kilo Code, Pi) finds the reply it has just been given too. When a new question comes, both models' chat
  templates leave out what was thought before it, so the prompt is another one from the first such place on: up to there it is found on the mixture of experts; on the dense
  model, whose sliding-window layers keep only the end of a conversation, nothing is (docs/serve-api.md, on the prefix cache).
- An agent that does not send them back (OpenHands, Codex, Claude Code, Hermes Agent, Continue) finds everything up to its last prompt's end, and, but for Continue's `cn`, most of its session when it takes it up
  again. `cn` 1.5.47 found next to nothing of it then; why was not looked into.
- The mixture of experts has recurrent layers, whose states are kept every 2,048 tokens: a prompt goes on from the last such place.
- aider sends the files anew in each request in place of a conversation that grows, so little of its prompts is the same.

## What did not work, and why

- Cline 3.0.77 takes a session up again only in a terminal's window (`cline --id ID "WORDS"` without one ends with "interactive mode requires a TTY"), so the last question was not asked.
- OpenHands 1.16.0 was installed from its own release (`openhands-linux-x86_64`). From PyPI it does not start: `authlib`, which it imports, is not installed with it.
- aider 0.86.2 shortens the history of a model it does not know from 1,024 tokens on, with a request of its own; these runs had `--max-chat-history-tokens 8192`, which `glyd connect aider` now
  prints. On the dense model it stopped before the test passed, and was told to go on once.
- On the dense model Codex 0.180.0 was told to go on once: the model had ended a turn with what it was about to do and no call. Continue's `cn` 1.5.47 was told twice: its first two starts there ended
  with nothing printed.

## Runs that are not in the file

- Some runs were cut off when the server's time on the card ended: Codex, Hermes Agent, Qwen Code and Kilo Code on the dense model, aider (twice) and Hermes Agent on the mixture of experts. All but
  Kilo Code's were made again. aider's two were without `--max-chat-history-tokens`: in the second the test had passed, and aider was still shortening its history minutes later.
- Four runs on the dense model (Claude Code, `cn`, Hermes Agent, Qwen Code), which all passed, shared the server two at a time by mistake, so their counts are not theirs alone; they were made again.
- Claude Code ran with `CLAUDE_CODE_MAX_CONTEXT_TOKENS` on the dense model and without it on the mixture of experts.

## Not run

- Kilo Code and Pi on the dense model.
- Windows and macOS; an editor's extension or a desktop window of any agent; other models and levels; two agents at once.
- One run of each agent on each model: a model's words differ from run to run, and so do the turns.
