# Tools against `glyd serve`: Nemotron 3.5 30B at wren on an RTX 4080 SUPER (#1679, #1680, #1684, 2026-12-29)

One line for each run in [results.jsonl](results.jsonl): its version, what it was set up with, its task, whether it passed and, for an agent, the requests it made. The guide's
table (docs/guide/src/tools.md, What works) has these rows.

**The server.** `glyd serve nemotron3.5:30b-a3b:wren --context 65536 --yes` on Linux, a 16 GB card, part of the experts in the host's memory. `glyd` in each line says
which build served: the release candidate, or main with the change that this record came with.

**The task of an agent** (`agent`). A small Python project of three source files whose tests fail for two faults, in two of the files. The agent is told to run the tests, find
out why they fail, mend the source and not the tests, and run them again until they pass. It passes where the tests pass afterwards, run by the check and not
by the agent; the test files are as they were; and the agent's own record or the check's shows that it ran the tests. Each agent had a container, a home folder and a
copy of the project of its own, and was told once, with no question asked in between.

**The task of a chat program** (`chat`). Two turns, streamed: the first tells the model a name and an age, the second asks for both. It passes where each reply came in
pieces and the second has both (for `llm`, a command line that prints, the pieces were not counted).

**Set up.** `glyd connect TOOL --write` where the line says so: the file it made was used as it is. Else the lines that `glyd connect TOOL` prints; or, `by hand`, the
program's own settings for an OpenAI base URL.

**The key.** Codex, OpenCode, Kilo Code, Pi, Qwen Code and Goose were each started once more on the file that `--write` makes where the server has a key, against a stand-in
that notes what it is asked: the key arrived from `GLYD_API_KEY`, and it was in none of the files.

## Not run

- Windows and macOS; an editor's extension or a desktop window of any of the tools; another model.
- Tools that need an account, a key of their maker's or terms accepted before they start.
