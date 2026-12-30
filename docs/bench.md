# glyd bench

One harness for the speed of a server, one JSON format for the result, and a gate that holds a change to the last result on the same GPU. The code is `glyd-engine/src/bench.rs`; the command is
`glyd-engine bench` (and `glyd bench` where the `glyd` program passes it on). The earlier `glyd-engine bench DIR` (one sequence, each decode step timed on the host) is `glyd-engine microbench DIR`.

## Measure

```bash
glyd-engine bench ibm-granite/granite-4.2-3b:wren --suite gate --runs 5 --no-draft --out result.json   # starts `glyd-engine serve` of this program, measures it, stops it
glyd-engine bench --against http://127.0.0.1:8001 --suite bar --out vllm.json   # any OpenAI-compatible server: vLLM, SGLang, llama.cpp
```

A server that asks for a key gets the one in the variable `--api-key-env NAME` names. It goes over https, or to this computer; over plain http to another computer only with `--send-key-over-http`.
With `--own-glyd` it goes to a Glyd of this account on this computer, on connections that it has proved itself on, one for each request; the first that is not proved ends the bench. The key is in no result.

For each load (a prompt kind and a number of simultaneous requests) it runs a warm-up round and `--runs` rounds. Every prompt is different from its first token on, so no prefix is shared; the prompts
are fixed (`bench::prompt`: a question of about 35 tokens, or random words of a fixed seed to 1,000 to 32,000 tokens and a question that ignores them), so two runs of two programs read the same text.
Each request is a streamed chat completion at temperature 0 with `--max-tokens` (128) and thinking off.

| Suite | Loads |
| :--- | :--- |
| `gate` (default) | short x1, short x8, 1k x1, 4k x1: what a pull request is held to |
| `bar` | short, 2k and 4k prompts, each at 1, 4 and 8 at once: the speed bar's matrix (docs/adding-a-gpu.md) |
| `full` | short at 1, 8, 64 and 256 at once; 1k, 4k and 32k at 1: everything R8 lists (64 and 256 at once need the server to take them: R11) |
| `arrive` | 8 requests one after another: short prompts 100 ms apart, 1k 250 ms apart, 4k 500 ms apart. The later prompts come in while the earlier replies are being written |
| `chat` | conversations of 4 turns that begin with a 1k and a 4k prompt, 1 and 8 of them at once: each later turn resends the conversation and adds a question; and `talk`, single requests of people's lengths, 1 and 8 at once |
| `shared` | 8 requests 250 ms apart whose 1k or 4k of notes are the same and whose questions differ (`same1k`, `same4k`), and 8 conversations of 4 turns that begin with the same 4k (`same4k*4`), and 8 agents of 8 turns with the same 4k of tools (`agent*8`): what a server shares of a start it has run |
| `long` | 16k and 32k prompts, 1 and 4 at once |
| `batch` | `talk` at 64 and 256 at once: a batch handed over whole, whose figure is the tokens a second in all |
| `occupancy` | short at 1, 8, 32 and 64 at once: one-token and batched decode as shares of the ceiling, the datacenter occupancy check of P20 (benchmarks/consumer/README.md) |

`--loads short:1,4k:8` names loads by hand. `4k+250ms:8` is 8 requests of 4k prompts, each begun 250 ms after the one before, not all at once: what a server does when a prompt comes in
while it is writing other replies shows in that load's first-token time and in the 99th percentile of the gaps between tokens (a reply that stops while a prompt runs has a long gap). Such a load has
no prefill rate, and its name in the result is the kind as written (`4k+250ms`).

`1k*4:8` is 8 conversations of 4 turns, each begun with a 1k prompt. A later turn sends the conversation so far (the prompts and the replies it got) and a short question more, as a chat client
does. The load's `ttft_s` is the first turns' first token and `ttft_later_s` the later turns'; `prefix_hit_rate` is the share of the prompt tokens of the measured rounds that a glyd server found
in its cache (its `/stats`; the server the bench starts is told its callers are one user, `GLYD_ENGINE_CACHED_USAGE=1`, so it says; null for a server given with
`--against` that does not). A server that keeps nothing of a prompt it has seen runs every turn from its first token: its later turns' first token grows with the
conversation and its hit rate is 0. `1k*4+250ms:8` begins the conversations 250 ms apart. The server `bench` starts is asked for as many users as the heaviest load sends (up to the scheduler's 128; `--users N` says otherwise): `serve` alone takes 4, and 8 requests at once would be 4 and 4 waiting. Where the server's plan holds fewer (its `/v1/glyd/info` `limits.concurrency`), the bench says so before it measures and the result keeps it as `server.concurrency` beside `server.users`. A load that fails is counted (`errors`), not hidden.

Two kinds have requests of different lengths, log-normal and made from the seed, with nothing downloaded. `talk` is single questions with about the mean lengths published for
ShareGPT's conversations (161 tokens in, 338 out; a prompt is cut at 1,024 tokens and a reply at 1,024). `agent*8` is an agent's conversation: about 4k tokens of tools that every request
begins with, a task of its own, short replies (120 tokens in the mean), and in each later turn what a tool gave back (300 in the mean); its lengths are this bench's own choice. Their replies are
asked for at the length drawn (`max_tokens` with `ignore_eos`, which a server that does not know it may not follow), up to `--max-tokens` where it is given. The text is random words, so prompt
lookup finds little in it.

Per load and run: time to first token, decode tokens/s a user (tokens after the first over the time from first to last), the inter-token latency (its mean and the 99th percentile of every gap), decode tokens/s
in all (every user's tokens after the first over the span from the earliest first token to the last token), and prefill tokens/s (the prompts' tokens over the slowest first token). A user's figure
is the median over the requests of the round; each file keeps, for each figure, the runs' **mean, standard deviation, median, smallest, largest and the runs themselves**.

The peak GPU memory is sampled every 100 ms from `nvidia-smi` while everything runs. Before the server starts the harness looks at the GPU five times 0.3 s apart: if its median utilization is past 10% or
more than 2,500 MiB are in use, the result says `contention.busy_before: true` and the gate will not decide on it.

## Goodput: requests at a rate, held to targets

```bash
glyd-engine bench MODEL --loads talk:200 --rate 1,2,4,8 --ttft-ms 500 --itl-ms 50 --out result.json   # each rate, and the highest that passes
glyd-engine bench MODEL --suite shared --rate 1..32 --ttft-ms 500 --itl-ms 50                         # the highest rate, searched for
glyd-engine bench --against http://127.0.0.1:8001 --loads talk+4rps~0.5:200 --ttft-ms 500             # one load at one rate, in bursts
```

**Targets.** `--ttft-ms` is the target for the time to a request's first token and `--itl-ms` for the mean time between its tokens (first to last, over the tokens after
the first). A request is good where it met every target given; the **goodput** of a load is its good requests a second, and their output tokens a second, over the round from its start to the
end of its last request. A request that failed, was refused or broke off is never good and counts among those asked, as do the turns of a conversation that were not asked because an earlier one
failed. A reply of one token has no time between tokens and is held to its first token alone. Targets work with every load, at a rate or not.

**Rates.** With `--rate` the requests of a load come at that many a second by a schedule, whatever the server has answered by then: a server that falls behind gets a longer queue, not fewer requests.
The gaps between them are random (a Poisson process); `--burstiness` under 1 makes them come in bursts, over 1 more evenly (a gamma distribution of that shape), `inf` all one gap apart. A round
of N requests is scheduled over exactly N divided by the rate. Each request is timed **from its moment in the schedule**, not from when it was sent, so a delay of the client's own is in the figure and
not hidden (`sent_late_ms` is the longest). For conversations the rate is of conversations begun; a later turn follows the reply before it and is timed from when it is sent.
`--seed` (1000) is what the schedule, the prompts and their lengths are made from.

`--rate` sends `--requests` (100) of each kind of the suite, each kind once, or as many as `--loads` says; with it `--runs` is 1 and the warm-up a few requests at once before the first rate. A load
can name its own rate instead: `talk+4rps:200`, `talk+4rps~0.5:200`. The server the bench starts is asked for as many users as requests may be there together, up to 128: `--users` says otherwise.

**The highest rate.** A rate passes where at least `--good-share` (0.9) of the requests asked were good. Of a list (`--rate 1,2,4,8`) every rate is measured; `--rate 1..32` doubles the rate from
the first until one does not pass, then halves the gap until its ends are within a tenth of each other. The answer is the highest rate that passed with every lower rate measured passing too. Where no higher
rate was measured and missed (`past_it: false`), the server may take more. One round of 100 requests is a small sample: ask for more requests, or more runs, before a close comparison.

In the result every cell has `requests` (the percentiles of all its answered requests), a load with a target `goodput`, one at a rate `arrivals`, and a sweep adds `rate_sweep`. The gate compares the
metrics it always has, and a result without these fields is read as before.

## Engines side by side: `--report`

A result says which engine served it and what a comparison groups it by: `--engine NAME` (`glyd` for the server the bench starts), `--source REPO` (the
Hub repo whose weights the server runs; the bench's own model without its tag by default), `--bits B` (bits a weight; a Glyd level's by default) and
`--params B` (parameters, in billions), kept under `server.engine` and `model.source`, `model.bits`, `model.params_b`.

```bash
glyd-engine bench --report DIR [--title TEXT] > DIR/README.md
```

reads every result under DIR and writes the comparison page as Markdown: per GPU and its tier (8, 12, 16, 24 or 32 GB), each engine's largest model
(by `params_b`) whose decode one user at a time on a short prompt is 20 tokens/s or more with no failed request, then each model's results side by
side (the most bits first) with the files beside each (`NAME.cmd`, `NAME.log`) and the sides that did not run (`NAME.skip`). `scripts/consumer_bench.sh`
makes such a directory for a release (benchmarks/consumer/README.md).

## Where the time goes: `GLYD_PROF=1`

A development build (the default features) set `GLYD_PROF=1` times the description executor's passes by operation on the GPU itself, with no external profiler
(`glyd-engine/src/dynamic/prof.rs`): a CUDA event after each operation of every pass, inside the step's graph where a decode step replays one (each sequence's graph
holds its own events). `bench` starts its server with the variable, reads the server's figures of each load's measured rounds (`GET /v1/glyd/prof?reset=1`), prints them
under the load's line and keeps them in the load's cell (`gpu_profile`); `glyd-engine run` prints them when it ends.

```bash
GLYD_PROF=1 glyd-engine bench ibm-granite/granite-4.2-3b:wren --loads short:1,short:8,1k:1,4k:1 --runs 3 --no-draft --out prof.json
```

For each kind of pass (decode rows alone, a prompt's chunk alone, or both in one pass; prompts grouped by the power of two above their tokens) it gives the passes, how many
were a graph's replay, the GPU time a pass and each operation's share (`norms`, `attention: qkv product`, `attention: preparation (norms, rotary, cache write)`,
`attention (global)`, `attention: o product`, `MLP: gate and up product, SiLU`, `MLP: down product`, `head`, ...). An eager pass's operation is timed from the event of the
one before it, so a host slower than the GPU shows as GPU time: `queued_ms`, the host's time to queue the pass, close to its GPU time says the pass waits on the host.
For each kind of step (a call of the scheduler's step) it gives the wall time, the GPU time of its passes, the rest (the host's work, the copies and the waits around the
passes) and the time from one call's end to the next one's start (the scheduler, the sampler, the server; for prompts it holds the time no request was waiting). The
events cost a little (about 2 µs each in a graph on an RTX 4080 SUPER, measured 2026-10-22: docs/ceiling.md): read the speeds from a run without the variable. Operations an executor family runs with no event of their own are
counted in the next operation that has one.

Beside each time it prints the kernels launched: of the pass, of each operation, and of one layer of each kind the model has (`a layer of short convolution and an MLP (13 a pass)`),
with that layer's operations and their times. A launch costs a few microseconds whatever it computes, so a layer of small operations is paid by the launch. A decode step that
replays its graph launches the kernels captured in it as the graph's nodes: they are counted at the capture and again at each replay, and the pass's line says how many of its
launches were such nodes. What a step launches before its graph (the embedding's rows) is counted and not timed; what is launched between one pass and the next (the sampler's
candidates, the cache's copies out) is given apart. Every kernel of the engine's is counted, where it is launched (`glyd-engine/src/launches.rs`); the launches cuBLAS makes inside
its own products (an A10's or an A100's prompt passes) are not seen, and a copy or a fill is no launch. With the variable off nothing is counted.

The profile waits for each prompt pass to end before it reads the pass's events, so what the host otherwise does beside a pass runs with the GPU idle: the copies of the cache to
the computer's memory (`--kv-host-memory`) show as 16 to 64 ms of host time and idle GPU a pass of 2,048 tokens on an RTX 4080 SUPER, where a 6,000-token prompt without the
profile takes 0 to 9 ms longer for them. Read the operations' times from the profile, and the time between passes from a run without it.

## The ceiling

`pct_of_ceiling` of a load is its decode tokens/s a user over the ceiling: the memory's bandwidth over the weights' bytes a token. The bandwidth is the spec sheet's for the GPU's name (`bench::spec_bandwidth`:
736 GB/s for an RTX 4080 SUPER, 3,352 for an H100 SXM; `--bandwidth-gbs` for any other) and the bytes are what the server says it holds (`/v1/glyd/info`, `memory.weights_bytes`) or `--weights-gib` (the gate's model, Granite 4.2 3B at the wren
level in the engine: 1.93 GiB, 2,072,623,678 bytes by `glyd-engine fit --json` in the record of 2026-12-07 under `benchmarks/gpu/rtx4080s-ci-models-2026-12-07`, a ceiling of 355 tokens/s on the RTX 4080 SUPER). KV reads are not counted, so a long prompt's share is lower than its ceiling would make it. The engine drafts for
Gemma 4 (speculative decoding, 8 tokens a round) and, by prompt lookup, on any model whose state it can go back in, which can pass the ceiling:
`--no-draft` starts the server without it, and the gate's results are taken that way.

## Speculative decoding: `--draft-compare`

```bash
glyd-engine bench MODEL --suite draft --draft-compare --runs 3 --out draft.json
```

measures every load twice: on a server that drafts (a draft model where the model has one, else prompt lookup), then on one started with `--no-draft`.
The result is the first measurement's, with `without_draft` (the second's cells) and `draft_speedup`: each load's median decode tokens/s a user both
ways and their ratio. The `draft` suite is `short` (a reply that writes its own text) and `edit` (a program written out again with one change, most of
the reply the prompt's own tokens, which prompt lookup drafts), each alone. Several replies at once are drafted too on most models (docs/serve-api.md, `draft`), with fewer drafts each:
a step of rows that decode has 16 for them and their drafts, so 16 replies that all decode leave none for a draft.

## The format: `glyd-bench/1`

```text
schema, label, recorded_unix
machine      gpu, driver, memory_mib, max_sm_mhz, max_mem_mhz, power_limit_w, compute_capability, cpu, cpu_threads, os, arch
model        id, argument, level, weights_bytes, weights_source, source, bits, params_b
bandwidth    gbs, source
versions     glyd_engine, git, server
server       against (the URL, or null), engine, started_by_bench, users (asked of a server the bench starts), concurrency (what the server says it runs at once)
config       suite, loads, runs, warmup, max_tokens, seed, open_loop (rate, burstiness, ttft_ms, itl_ms, good_share: as asked)
quality      null, or with --eval gsm8k and tools: each problems, correct, accuracy; tools also wrong[] {question, form, why} and failed[]; with --quality next_token, kl_vs_ref
contention   busy_before, utilization_median_pct, before, after (memory, utilization, clocks, the computer's load)
idle_mib, peak_mib
cells[]      prompt, conc, prompt_tokens, errors, measured_unix (when its measured rounds began and ended), ceiling_tps_per_user, pct_of_ceiling,
             ttft_s, decode_tps_per_user, itl_ms, itl_p99_ms, agg_tps, prefill_tps: each {mean, sd, median, min, max, runs[]}
             requests: asked, answered, per_s and output_tps {mean, sd, median, min, max, runs[]}, ttft_ms, itl_ms, prompt_tokens and output_tokens {mean, p50, p90, p95, p99, max}, sent_late_ms
             goodput (with a target): ttft_ms, itl_ms (the targets), good, share, per_s and output_tps {mean, sd, median, min, max, runs[]}
             arrivals (at a rate): rate, burstiness
             (prompt_tokens of a cell is null where each request has a length of its own: `requests` has their spread)
             gpu_profile (GLYD_PROF=1 only): passes[] {kind, rows, prompt_tokens, passes, graphs, gpu_ms, queued_ms, launches, launches_in_graphs, launches_between_passes,
                                                       ops[] {op, ms, share, launches}, layers[] {kind, layers, ms, launches, ops[] {op, ms, launches}}},
                                             steps[] {kind, calls, wall_ms, gpu_ms, host_ms, between_ms}
             cluster (a cluster only): machines[] {load_pct, heat_max_c, joules}, joules_per_token
rate_sweep[] (--rate with a target)  prompt, requests, burstiness, good_share, ttft_ms, itl_ms, highest_rate, past_it, points[] {rate, share}
cluster      null, or what the figures were measured on (`glyd cluster bench`): machines[] {name, system, processor, release, memory, coordinates, gpus[]}, links[],
             models[] {model, level, context, sessions, layers, parts[] {machine, layers, bytes, device}}
```

## Whether the answers are right

```bash
glyd-engine bench Qwen/Qwen3.8-27B:linnet --loads short:1 --eval gsm8k:100,tools --out result.json
```

`--eval gsm8k` asks the first problems of GSM8K (30, or `gsm8k:N`) after the loads and counts the right results. `--eval tools` asks whether the model calls the tools it is given: 12 questions, each
in the three forms agents speak (chat completions, Messages, Responses), greedy and with no thinking, so 36 replies. Each question has one right outcome: a call of one tool with the right values in the right
types, a list of objects, the next call after one or two results, words made of a result, or words alone where no tool is needed. A call is judged by its values, not by its form alone, and every wrong
one is told with what was wrong in it. A request the server refused or broke off says nothing of the model: it is counted under `failed` and not as wrong. Two levels of one model compare by these counts
only roughly: 36 replies are few.

## A cluster

A cluster's machines are looked at once a second while a load runs. `joules` is the energy of a machine's GPUs over the measured rounds, and `joules_per_token` that of all machines for each token
of the replies: null where a machine does not say its power, or where the rounds took less than three seconds. No address and no id of a machine is in the result.

## The gate

```bash
glyd-engine bench --compare BASE.json CAND.json [--history DIR] [--z 3] [--floor 0.003]
```

Each of four metrics (decode tokens/s a user, in all, prefill tokens/s, time to first token) of each load of CAND against BASE's medians. A change is a **regression where it is worse by more than the noise band**,
and the band is measured, not a percentage chosen:

- the spread of the runs: `z` (3) times 1.25 times the square root of the sum of each file's (standard deviation over its mean)^2 over its runs: the standard error of the two medians;
- where `--history` holds three or more earlier results on the same GPU and model, the spread of their medians from one session to another (`z` times its relative standard deviation times the square root of 1 + 1/k): runs
  within a session do not see the GPU's clocks, the host's load or the server's restart, sessions do; the band is the larger of the two, and the base each load's metric is held to is the median of those
  results (BASE's own for fewer than three), so one odd run of main is not what every change after it is judged by;
- a floor of 0.3% (`--floor`), the resolution of the figures.

Exit 0: within the band. Exit 1: a regression (or failed requests). Exit 2: not decided, the candidate was measured on a busy GPU. Results of different GPUs or models are refused: a gate compares a GPU with itself.
`--synthetic F` scales CAND's speeds by F (its times by 1/F) first: the gate's own test (`--synthetic 0.8` must exit 1; CI does it).

### In CI

`ci.yml`'s job `gpu-bench` runs on the self-hosted GPU machine (the repository variable `GPU_RUNNER`) by hand only (`gh workflow run ci.yml --ref main -f task=gpu-bench`; never on a pull request or a timer): it measures the gate's loads on Granite 4.2 3B at the wren level (released 2026-08-07, so `bench --bar` takes a result of it without `--stale-ok` until 2027-02-07; the gate, which compares a GPU with itself, does not look at a model's age) and keeps the result in the runner's volume as
main's last on that GPU (`/cache/bench/main-GPU.json`, with the last 20 in `history-GPU/`) once it has passed `bench --compare` against main's last result and the synthetic
slowdown; a run by hand on another ref is compared and records nothing. A result taken while the GPU was busy (other jobs of the runner do not wait for it) is taken again, up to 20 times 45 s apart.

### Where the noise band is

From the runs of the workflow itself: the project's GPU machine runs GitHub Actions jobs only (a model is measured in CI, or on a rented GPU, never by hand on it), so main's results keep in `history-GPU/` as its runs on main come, and
from the third on the gate's band takes in the spread from one session to another. Until then it is the spread of the runs of the two files with a floor of 0.3%. The floor of 0.3% was chosen from an earlier
measurement of five sessions on a model older than six months (decode within 0.03-0.12% from session to session, the prefill of a long prompt and a single request's first token within 0.15-0.4%); its GPU, date
and data were not kept, so no record in the tree backs those figures.

A change of the bench's model (or a new GPU) starts the history again: `bench --compare` reads only the results of the same GPU and model, so while main's last result on a GPU is another model's a
run of the bench passes with "no history yet for this model" and is held to nothing. A run on main then records the first result as main's last; from then the next run is held to that one result with the spread of the
runs, and from the third result of the model in `history-GPU/` with the sessions' spread too (the earlier model's files stay there, unread, until newer ones push them out of the last 20).

## The speed bar

`glyd-engine bench --bar ENGINE.json OTHER.json`: at every load the first server's decode tokens/s, in all and for a user, and its time to first token at
least the second's within 3%, its peak memory lower; a pass prints the line for `GPUS`, per (GPU, family) (`--family`), for a model released within 6 months (`--released`; exit 2 for an older one, `--stale-ok`). The same program measured both: docs/adding-a-gpu.md.

## Not yet

- Quality: the lossy levels' quality bar is its own command, `glyd-engine quality` (docs/quality.md: KL on four fixed texts and small task sets against the lossless level, a card per pack, publish or refuse). In the bench, `--quality` takes the next-token distribution (the top 20 log-probabilities of a raw completion of one token) after 48 prefixes of one fixed text and keeps them in the result; `--quality-ref RESULT.json` gives the KL against a reference result's (mean, largest, and at how many prefixes the best token is the same), and `bench --compare` holds a candidate to its base's (a mean past `--kl-max`, 0.005, or the best token changed at more than 5% of the prefixes is a regression). It needs a server that returns `logprobs` on completions (the engine's, vLLM, llama.cpp). Not yet: the logits fixtures' references of `glyd-engine/docs/logits-tests.md` in the result, and a reference result on a recent model (needs a GPU run: a rental).
- 64 and 256 at once: the `full` suite asks for them; the server answers as many as it takes.
