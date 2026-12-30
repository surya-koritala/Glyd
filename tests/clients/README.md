# Checks of the tools people use

Each file here runs a real client (an app, an agent, a library) against a running `glyd serve` and says whether it works. A tool is named as working in
[the guide](../../docs/guide/src/tools.md) only when its check has passed.

| To check | Run |
| :--- | :--- |
| The OpenAI, Anthropic, Ollama and LangChain libraries, and Open Responses | `run.sh URL [KEY]` |
| Coding agents, all with the same task | `agents_check.sh URL --glyd PATH [--only NAME,NAME]` |
| Open WebUI | `openwebui_check.py` |
| Agent frameworks and a gateway | `frameworks_check.py`, `ai_sdk_check.mts`, `crewai_check.py` |

The first comment of each file says what it needs and how to start it.

## Add a library or an app

You need a server to try it on. Any small model that calls tools will do:

```bash
glyd serve ibm-granite/granite-4.2-3b
```

Then write `tests/clients/NAME_check.py`. This is a whole check:

```python
#!/usr/bin/env python3
"""NAME against a running `glyd serve`.

    pip install NAME
    python3 tests/clients/NAME_check.py http://127.0.0.1:8000 [--key KEY]

Every check prints PASS or FAIL; the exit status is the number of failures.
"""
import argparse
import sys
import traceback

from openai import OpenAI  # the client you check

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("--key", default="none")
a = ap.parse_args()
client = OpenAI(base_url=a.base.rstrip("/") + "/v1", api_key=a.key)
failures = 0


def check(f):
    global failures
    try:
        f()
        print(f"PASS {f.__name__}")
    except Exception:
        failures += 1
        print(f"FAIL {f.__name__}")
        traceback.print_exc()


@check
def answers():
    r = client.chat.completions.create(model="glyd", messages=[{"role": "user", "content": "Reply with the single word: pong"}])
    assert r.choices[0].message.content.strip(), r


@check
def streams():
    parts = client.chat.completions.create(model="glyd", messages=[{"role": "user", "content": "Count to five."}], stream=True)
    assert len([p for p in parts if p.choices and p.choices[0].delta.content]) > 1


sys.exit(failures)
```

What makes a check useful:

- **It uses the tool as a person does**: the tool's own calls and its newest release, set up as its documentation says. Nothing in the tool is replaced.
- **It covers what the tool relies on**: an answer, a stream, a tool called and its result sent back, and what the user sees when the server says no.
- **It does not hang on the model's words.** Ask for something any model can do, and check the shape of the answer: that a tool was called with the right
  city, not how the sentence about it reads.
- **It says what it found when it fails**, so that the line in the log is enough to go on.

`langchain_check.py` is a short one to copy from, with three APIs and a tool call.

## Add a coding agent

`agents_check.sh` gives every agent the same small project with a failing test, in a container of its own. An agent passes when the test passes, the test
file is as it was, and the agent ran the test itself. To add one, put four lines in `agent_task.sh`, each beside those of the others:

1. how it is installed, at its newest release
2. how it is set up for Glyd: `glyd connect NAME --write` where that knows it, else the settings it reads
3. how it is told something with nobody there to answer it, and how it goes on in the same session
4. how it prints its version, where that is not `NAME --version`

Then add its name to the list in `agents_check.sh` and run it alone:

```bash
tests/clients/agents_check.sh http://127.0.0.1:8000 --glyd "$(command -v glyd)" --only NAME --out results
```

`results/NAME.log` has all that the agent said, and `results/results.jsonl` the result. The guide's [table](../../docs/guide/src/tools.md) is made from such lines and not by hand: put
the file in a folder of its own under `benchmarks/gpu/`, with a README.md that says what it ran on, and run `cargo xtask tool-tables`.

## Send it

Open a pull request with the check, and say which version of the tool and which model it passed with ([CONTRIBUTING.md](../../CONTRIBUTING.md) has the rest).
A check that finds a fault is welcome too: open an issue with the form
["A tool does not work with Glyd"](https://github.com/surya-koritala/Glyd/issues/new?template=tool_bug.yml) and link it.
