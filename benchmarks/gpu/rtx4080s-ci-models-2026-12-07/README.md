# CI's real-model jobs on recent releases: Granite 4.2 3B and LFM3-1.7B, RTX 4080 SUPER (2026-12-07)

CI's real-model jobs named two releases that are now more than six months old (`google/gemma-4-12B-it`, 2026-05-23, in the GPU tests, the speed bench
and the install check; `Qwen/Qwen3.5-9B` in the CPU pack job). They name two releases of the last six months instead, both measured on this card in
earlier records (`../rtx4080s-granite-4.2-3b-2026-12-04`, `../rtx4080s-lfm3-1.7b-2026-12-05`, `../rtx4080s-speed-table-2026-12-05`). This record is
the proof that the changed jobs' commands run on the new models: the commands of each changed job step were run by hand, as the workflow files give
them, on this machine.

| Where | Was | Is |
| :--- | :--- | :--- |
| `gpu-bench.yml` (the speed gate), default of `workflow_dispatch` and `BENCH_MODEL` | `google/gemma-4-12B-it:wren` | `ibm-granite/granite-4.2-3b:wren` |
| `gpu-bench.yml`, `BENCH_WEIGHTS_GIB` (the ceiling's bytes) | 6.3 | 1.93 |
| `gpu.yml`, `gpu-cloud.yml`, `gpu-tests.yml` `model` (end to end, the plan is what loads) | `google/gemma-4-12B-it:wren` | `ibm-granite/granite-4.2-3b:wren` |
| `gpu-tests.yml` `client_model` (the client checks, four users at once, the health and drain checks) | `google/gemma-4-12B-it:kestrel` | `ibm-granite/granite-4.2-3b:kestrel` |
| `install-check.yml` `MODEL` (the first answer after the installer, on the GPU runner) | `google/gemma-4-12B-it:kestrel` | `ibm-granite/granite-4.2-3b:kestrel` |
| `cpu-pack.yml` `model`, `revision` | `Qwen/Qwen3.5-9B`, c2022362 | `LiquidAI/LFM3-1.7B`, f382538c |

| Model | Repository, revision | Created | Size | Shape |
| :--- | :--- | :--- | ---: | :--- |
| Granite 4.2 3B | `ibm-granite/granite-4.2-3b`, 4e9c275e232f | 2026-08-07 | 7.33 GB | dense, 3.7B parameters |
| LFM3-1.7B | `LiquidAI/LFM3-1.7B`, f382538cba9c | 2026-10-23 | 3.48 GB | short convolutions and attention |

No job uses a model with experts: none of the changed jobs ran one on real weights before, so none was added.

Machine: one NVIDIA GeForce RTX 4080 SUPER (16,376 MiB, driver 595.99.02), AMD Ryzen 9 7950X3D (32 threads), the GPU job's image
(`nvidia/cuda:13.0.3-devel-ubuntu24.04`, `--gpus all --memory=28g`). The engine was built from main at b6f501e57 in that image
(`scripts/build.sh`: `cargo build --release --locked -p glyd-engine`, `GLYD_ENGINE_ARCHS=89`, no LTO; it calls itself `glyd-0.37.0`), `glyd-gpu` again after
the change below.

## How the jobs' steps were run

`scripts/extract.py` reads a workflow file and writes each named step's `run:` body to a file, with the workflow's own defaults put in for the
`${{ inputs.X }}` expressions; `scripts/runsteps.sh` runs those files in order as Actions runs a step (`bash -e`, or `-eo pipefail` where the job says
`shell: bash`), `scripts/job.sh` in the job's image and memory cap under the machine's GPU lock. The commands are the workflow files' text; what
differs from a job:

- The Hub cache, the packed models and the bench results (`/cache/bench`) are directories of this record's own, not the runner's volume (the CI cache
  was mounted read only, for the toolchain). Both models were downloaded for it with `glyd-engine pull` (no token).
- The bench step's wait for a quiet machine (`/proc/loadavg` under 4, up to 20 minutes) was cut to 30 seconds: the machine's load was 12 to 26 during
  every session, from CI's CPU jobs, which the wait would have outlasted. The speeds below are those of a loaded machine; the job says its load before
  each attempt, and so does the log.
- The Python environment of the client checks was made beforehand in a directory of its own (`pip install openai anthropic ollama requests jsonschema`,
  as the step does), so that the step's own `pip install` found it satisfied.
- The machine's GPU runner was serving CI throughout, and every run here started while the job on it was not yet at the card (still building, or
  in the bench job's quiet-machine wait), under the machine's GPU lock, and was over in one to two minutes.
- `install-check.yml`'s step runs the installed `glyd`; the engine binary, which `glyd run` is, ran the same command.

## What was run, and what came of it

`logs/` has each job's output; `results/` the files it wrote.

| Step (workflow) | Command, on the new model | Result |
| :--- | :--- | :--- |
| `glyd-engine fit --json` (`results/fit-*.json`) | Granite 4.2 3B at wren, kestrel, penguin | weights 2,072,623,678 bytes (1.93 GiB), 2,987,506,238 (2.78 GiB), 4,940,780,544 (4.60 GiB) |
| end to end (`gpu-tests.yml`) | `run granite-4.2-3b:wren --prompt "What is 17 + 25? Answer with the number only." --no-think`, grep 42 | 42. First start packed the 2.1 GB level in 20 s, ready in 22 s |
| the plan is what loads (`gpu-tests.yml`) | `fit --json`, `run` with `GLYD_PLAN_REPORT`, `cargo xtask ci-plan-check` | passes: planned 1.93 GiB of weights and 5.68 GiB of GPU memory; loaded 1.93 GiB of weights, the GPU lost 4.91 GiB (14.77 GiB free) |
| the clients (`gpu-tests.yml`), kestrel at 8,192 tokens | the OpenAI, Anthropic and Ollama checks and the Open Responses schema check | OpenAI 13 of 15 on the first try (below), then all 15; Anthropic 8, Ollama 10, Open Responses 6, all passed |
| four users at once (`gpu-tests.yml`) | `concurrentcheck --users 4`, replies one a pass and prompts together | PASS both: 62 tokens in 0.19 s at once (334 tokens/s), 0.34 s one after another |
| health and drain (`gpu-tests.yml`) | `opscheck` | ready after 2 s; metrics, traces and the drain ok (the reply in flight ended whole, exit 0 2.5 s after SIGTERM) |
| the first answer (`install-check.yml`) | `run granite-4.2-3b:kestrel ...`, grep 42 | 42 (kestrel packed in 12 s, ready in 14 s) |
| CPU pack (`cpu-pack.yml`, the action) | `intake` of LFM3-1.7B at its pinned revision from an empty Hub cache; `pack --layout i6` (kestrel) and `i4` (wren); `glyd-gpu verify packed --device cpu` | intake exit 0 (286 of 286 tensors read; penguin, kestrel, linnet and wren run); both packs made in 12 and 15 s; verify: 143 tensors decode to glyd.json's sha256 and 143 saved as they are match theirs (after the change below) |

### The speed bench: the first numbers of the model

`glyd-engine bench ibm-granite/granite-4.2-3b:wren --suite gate --runs 5 --no-draft --weights-gib 1.93`, two sessions one after the other
(`results/bench-session-1.json`, `-2.json`; median of five runs; the ceiling is 736 GB/s over 1.93 GiB, 355 tokens/s a user). The load before the
first was 26.3, before the second 12.3; neither was flagged busy (`busy_before` false: the card at 567 MiB, 0%).

| Load | Decode tokens/s a user, session 1 / 2 | Aggregate tokens/s | First token, ms | Prompt tokens/s | Of the ceiling |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 36-token prompt, 1 user | 244.6 / 246.5 | 245 / 247 | 9 / 9 | 3,828 / 3,993 | 69% / 69% |
| 36-token prompt, 8 users | 221.7 / 222.7 | 1,714 / 1,743 | 36 / 32 | 7,456 / 6,804 | 62% / 63% |
| 998-token prompt, 1 user | 231.8 / 233.5 | 232 / 233 | 89 / 89 | 11,235 / 11,267 | 65% / 66% |
| 4,015-token prompt, 1 user | 208.2 / 210.3 | 208 / 210 | 359 / 356 | 11,225 / 11,261 | 59% / 59% |

The two sessions are within 0.5 to 1.7% of each other on a loaded machine. The earlier record's figures at this level, at 5 to 17 tokens, were 247
tokens/s (`../rtx4080s-granite-4.2-3b-2026-12-04`), and the speed table's at kestrel 189.5 (`../rtx4080s-speed-table-2026-12-05`).

### The gate with a new model

The workflow's own three steps, run in the order a runner meets them, in a results directory of this record's own:

1. A merge to main ("This result is main's last on this GPU"), with no result of the model in it: `no history yet for this model
   (ibm-granite/granite-4.2-3b:wren) on NVIDIA-GeForce-RTX-4080-SUPER: recording the first results`; session 1 became main's last and the first of the
   history.
2. A pull request (session 2 against it, "Held to main's last result"): `1 earlier results of this GPU and model in the history`, `within the noise
   band` (three "faster" flags, at bands of 0.5 and 1.4%; a band is the runs' spread with a floor of 0.3% until three results are in the history). Then "The gate
   fails a slowdown": the result with every speed at 80% failed, 4k x1 decode 19.2% worse against a band of 1.3% (`results/synthetic.txt`), exit 1 as the step
   requires.
3. A pull request while main's last result is another model's (the runner's state at the time of the change, simulated by renaming the model in the
   recorded file to `google/gemma-4-12B-it:wren`): `no history yet for this model (ibm-granite/granite-4.2-3b:wren) on NVIDIA-GeForce-RTX-4080-SUPER:
   the next merge to main records the first results, and this change is held to nothing (main's last result here is of google/gemma-4-12B-it:wren)`,
   exit 0; the synthetic-slowdown step exits 0 at once. This is what the pull request that changes the model gets.

The runner's `history-GPU` directory holds the last 20 results, all of Gemma 4 12B: `bench --compare` reads only the results of the same GPU and model, so
they are not read, and they leave the directory as the new model's results arrive.

## What was found

1. **Two client checks failed on Granite, which thinks by default.** `response_format_json_schema` and `responses_json_schema` of
   `tests/clients/openai_check.py` ask for 200 tokens and did not turn the thinking off as the checks of words do: the template's thinking took the
   tokens (the chat's content was empty, the Responses' output cut inside a string: `logs/clients-before-the-check-fix.log`). They now send
   `chat_template_kwargs: {"enable_thinking": false}` and `reasoning: {"effort": "minimal"}`, as the neighbouring checks do; with that all 15 pass
   (`logs/clients-and-serve.log`). Gemma 4's template does not think by default, which is why it never showed.
2. **`glyd-gpu verify` refused LFM3's pack.** `glyd verify: glyd.json: model.layers.0.feed_forward.w1's tensors are not its own: ["...w1.weight",
   "...w3.weight"]`: the verifier's table of merged groups knew `gate_proj` with `up_proj` and not LFM3's `w1` with `w3` (its gate and up projections),
   so the CPU pack job in pack mode would have failed at its last step on its new default. `glyd-gpu/src/save.rs` has the pair now, with a test
   (`a_feed_forwards_merged_w1_and_w3_verify`); the job's plan mode, which runs on a pull request, does not verify and was not affected.
3. **Not changed: the planner's prediction for Granite at wren.** `fit` on this run predicted 148 tokens/s (133 to 163), "class prior: sm89's 6 records";
   the bench measured 245 at one user and a short prompt (2026-12-04's `fit` predicted 229 from 4 records). Nothing here depends on it.

## What was not run

- The AWS L4 (24 GB) runners: nothing was started there. The plans say the models fit (Granite at wren 6.4 GiB of the card at 32,768 tokens, at kestrel
  7.3 GiB), but no step ran on that GPU.
- The other steps of the GPU job (kernel checks, logits, level checks, the random-model families) do not use the models, were not changed and were not run here.
- `install-check.yml` against a release: it needs a published release's installer; the command after it ran as above.
- Quality of any lossy level of the two models; nobody's output but the checks' own was read.

## Downloads and disk

`ibm-granite/granite-4.2-3b` (7,329,258,792 bytes, 2 minutes) and `LiquidAI/LFM3-1.7B` (3,475,560,083 bytes, 1 minute) by `glyd-engine pull`, no token,
into the record's own directory (`scripts/pull.sh`), deleted with it when the work was done; free on the disk 173 GB before, 145 GB after both (others use the disk too). The
runners' Hub caches were not touched. The jobs download the models once per runner, into the runner's own cache; `google/gemma-4-12B-it` and the other
earlier models stay in a runner's cache until its owner removes them.

## Files

- `scripts/`: `build.sh`, `pull.sh`, `extract.py`, `runsteps.sh`, `job.sh` (as the steps ran), `cpupack.sh` (the CPU pack action's commands for
  LFM3-1.7B).
- `results/`: `bench-session-1.json`, `bench-session-2.json` (`glyd-bench/1`), `synthetic.txt`, `fit-*.json`, `loaded-granite-wren.json`.
- `logs/`: `run-fit-install.log`, `bench-session-1.log`, `bench-session-2-and-gate.log`, `clients-before-the-check-fix.log`, `clients-and-serve.log`,
  `cpu-pack-kestrel.log`, `cpu-pack-wren.log`.
