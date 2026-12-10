# Ibis's model: `ibis/tests` against the common server, fast mode, RTX 4080 SUPER (2026-12-10)

`Qwen/Qwen3.8-Flash-Next`, released 2026-08-24. Served as `qwen3.8-flash-next:fast`: the hummingbird level from the fast pack of
`glyd/Qwen3.8-Flash-Next-hummingbird` (revision f35c5310). One line of #842, from #140.

**Result.**
- **The suites:** server 9 of 9, parallel 5 of 6, concurrent 5 of 5, vision 9 of 9, agents 18 of 19.
- **The agents' failing check** is the long tool loop (12 round trips). It is the model's own answer, not the server's. In every traced
  run each call's argument was the chain's right number, so the tool results reached the model. At the server's default sampling the
  model stopped after 12 calls in 1 of 6 runs. The other five made 20, 20, 20, 20 and 13 calls. Greedy, it stopped at 12 with the right
  number (8191).
- **The parallel check that failed this time:** the sixth, "each answer is the one it gets alone" (6 of 6 in the earlier run). It fails on
  a near tie of the model: whether to write a 39th "banana". The same request alone, asked three times in a row, gave 38, 38 and
  39 words. So the reply alone is not one fixed reply on this model's expert cache, as docs/serve-api.md says.
- No server bug was found, and no change was made.

Machine and engine as in `../qwen4/README.md`: the RTX 4080 SUPER (16,376 MiB), Ryzen 9 7950X3D, 60.9 GiB of RAM, CI's runners beside it,
**main at dda6bf322 (v0.39.0 and what merged since)**. Every server ran in a container of the GPU job's image under the machine's GPU lock,
once no other container had the GPU. Date: 2026-12-10, 06:10 to 07:10 UTC.

## How

- **The pack** (`runs/0-pull.txt`): `tools/download.sh --fast`, which is `glyd pull qwen3.8-flash-next:fast`, put 68.2 GB in 10 min 41 s
  into a Hub cache of this work: the model's own files and the fast experts. 189 GB were free on the disk before and 119 GB after.
  Deleted when the line was done.
- **The server**, as the folder's README runs it: `tools/serve.sh --fast 8142`, which is
  `glyd serve qwen3.8-flash-next:fast --port 8142 --context 32768 --users 4 --page ibis/tools --no-think --temperature 0.5 --min-p 0.1`,
  with `GLYD_BIN` the engine's `glyd`.
- **The plan:** the hummingbird level, 32,768 tokens for each of 4 users, 7.8 GiB of weights on the GPU, 4.8 GiB of cache. 81 places a
  layer of 512 experts are on the GPU and all 28.2 GiB of experts in the computer's memory; its tables (25.6 GiB) are read by rows from the
  checkpoint's files. Ready in 42 s; the card in use 14,143 MiB.
- **The tests** (`scripts/ibis.sh tests`, `runs/1-tests.txt`, each file's lines in `tests/`) are `tests/test_server.py`, `test_parallel.py`,
  `test_concurrent.py`, `test_vision.py` and `test_agents.py`, with `--url http://127.0.0.1:8142`, one after another on one server.
  They are the standard library alone, so no virtualenv was needed and nothing was installed. `tests/test_flow.js` was not run: it needs
  node, which this machine does not have, and nothing was installed.

| file | now | earlier (#812) | the time |
| :--- | :--- | :--- | ---: |
| test_server.py | 9 of 9 | 9 of 9 | 10 s |
| test_parallel.py | 5 of 6: "4 at once: each answer is the one it gets alone" FAIL, `[True, True, True, False]` | 6 of 6 | 11 s |
| test_concurrent.py | 5 of 5 | 5 of 5 | 47 s |
| test_vision.py | 9 of 9 | 9 of 9 | 6 s |
| test_agents.py | 18 of 19: "long tool loop (12 round trips)" FAIL: "20 calls, expected 2097151, final ''" | 18 of 19 | 72 s |

## The agents' check that fails: the long tool loop

**The request** (tests/test_agents.py `loop`). The system message: "You are an agent. Use the tools; never guess a tool's result." The
user: "Start from 1. Call next_number with 1, then call it again with what it returned, and so on: 12 calls in all, one at a time. Then
tell me the last number it returned." There is one tool, `next_number(n)`, and the test answers each call with 2n + 1. The test allows
600 tokens a turn and at most 20 turns, and sends no temperature: the server's default applies, 0.5 with min-p 0.1, from
`tools/serve.sh`. The check wants exactly 12 calls and the last number (8191) in the final text.

**Traced** (`scripts/ibis.sh trace`, `runs/2-loop-and-parallel-traces.txt`, `traces/loop-*.json`). `scripts/loop_trace.py` runs the
same loop and records each turn: the call's argument against the chain's own number, the reply's text, its finish and its usage. The
server's access log was on (`GLYD_ACCESS_LOG=1`).

| run | sampling | calls | every argument right | text beside the calls | the final text |
| :--- | :--- | ---: | :--- | :--- | :--- |
| the suite above | the server's default | 20 | (not traced) | | none: the loop stopped at 20 turns |
| `loop-default-1` | the server's default | 12 | yes | "Call 5 returned 63. Continuing." ... "Call 11 returned 4095. One more call to reach 12 total." | "The 12th and final call returned **8191**." |
| `loop-default-2` | the server's default | 20 | yes | none: each turn a call alone | none: stopped at 20 turns |
| `loop-default-3` | the server's default | 20 | yes | none | none |
| `test_agents.py --only loop`, twice | the server's default | 20; 13 | (not traced) | | none; "The last number returned was **16383**." |
| `loop-greedy` | temperature 0 | 12 | yes | "Continuing with 7." ... "One more call to reach 12 total, using 4095." | "The last number returned is **8191**. ..." |

- **The server did its part every time.** Every call in every traced run carried the right number: 1, 3, 7, ..., 1,048,575, each the
  last tool result. Every request was answered 200 (the access log), finished `tool_calls` or `stop`, and took 0.6 to 3.8 s.
  The first request of a start took 31 s, while the pack's 30.3 GB were still being mapped.
- **The model counts in its own words, or overruns.** In the runs that stop at 12 it writes the count beside each call. In those that
  run on, it writes nothing beside the calls and calls again after the twelfth (turn 12's prompt: 906 tokens, with the twelve results
  in it). One run stopped after 13. At the server's default sampling it passed 1 time in 6. Greedy, it passed once in one run. Fast mode's
  README says the loop "overruns now and then"; here it overran most times.
- No turn reported prompt tokens found in the cache (`prompt_tokens_details` absent; the test prints 0 a turn), so each turn's whole
  prompt, 339 to 1,277 tokens, was read again. This does not decide the check.

So the failing check is the model's answer at temperature 0.5: it loses count of its calls when it does not write the count down. That
is not a server fault. The test sends no temperature, so it asks for a sampled answer.

## The parallel check that failed this time

`test_parallel.py` sends four prompts (count 1 to 60, the alphabet, 50 down to 1, "Write the word banana 40 times, separated by spaces."),
each alone, then the four at once, each streamed at temperature 0. It wants each answer at once to be the answer alone. The banana one
was not, in both runs:

- In the suite, the banana answer at once had 39 words. Under a second server with `GLYD_ENGINE_BATCH_PREFILL=0`, each prompt read in a
  pass of its own, it had 38. The test does not print the answer alone.
- `scripts/ibis_parallel.py` asks the four prompts whole (not streamed, log-probabilities on), alone and then at once: the four were the
  same alone and at once, under both servers (banana: 39 tokens, 38 words; `traces/parallel-*.json`).
- `scripts/banana_trace.py` (`runs/3-banana.txt`, `traces/banana.json`) asked the banana prompt again and again on a fresh server.
  Whole and alone three times: 38, 38 and 39 words. Streamed alone three times: 39 each. Streamed beside the other three, twice: 39
  each. The last tokens' log-probabilities show why: at the stop, `<|im_end|>` and ` banana` are 0.25 nat apart in the first whole run,
  and level in the third (-0.6968 and -0.6968), which then wrote one word more. The same place's log-probabilities move 0.08 to 0.17 nat
  between those three requests asked alone.

The reply alone is therefore not one fixed reply here. The answer turns on a near tie, and the same request asked again of the same server
moves its logits. docs/serve-api.md says so for the models whose expert cache computes on the host, as this one's does (81 places a
layer of 512 on the GPU; the folder's README: the CPU computes the misses): by default a reply may depend on what ran beside it, and a request asked a second time
can differ from the first. `--exact-replies` is not held for models with experts (`../qwen4/README.md`). The earlier 6 of 6 met the
tie on the same side twice.

## What it does not say

- One machine, one pack (fast), one run of each suite. The tool loop was run seven times (above), and the banana prompt in the three ways
  above. Precise and best were not run.
- No speed is measured here; the times are the suites' and the requests' as they came.
- `tests/test_flow.js` was not run (node).
- Whether the prompt cache should have found the tool loop's earlier turns on this route was not looked into.
