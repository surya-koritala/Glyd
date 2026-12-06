# tools/

One paragraph for each folder: what it is for, who runs it, what it needs and where to start. None of this is needed to build or
use Glyd. Every script has a header that says how to call it; read it before a run.

Several of these start rented GPU machines on Runpod and cost money. They need `runpodctl` and a Runpod API key in
`~/.runpod/api_key`, and each has a `--dry-run` or a time cap that its header names.

## ci/

Sets up the machine that runs the GPU jobs of CI. `setup-gpu-runner.sh` registers an Ubuntu machine's NVIDIA GPU as a self-hosted
GitHub Actions runner and installs it as a service. A maintainer runs it once on the machine, as the user the runner should run as.
It needs the NVIDIA driver, Docker and the NVIDIA container toolkit (`--install-deps` installs the last two). `docs/ci-runners.md`
has the rest.

## runpod/

The launcher for one-off GPU jobs on Runpod, run from a laptop with no GPU: one pod a job, deleted when the job ends or a time cap
passes. Start with `rp_run.sh JOB.sh`; `rp_try.sh` retries it, `rp_class.sh CLASS JOB.sh` picks a GPU class from `classes.sh`,
`rp_guard.sh` and `rp_budget.sh` are the watchdogs for forgotten pods and for the spend, and `pull_export.sh` and `speed1.py` are
helpers. `jobs/` holds the job scripts of past runs. The folder's own `README.md` documents every script, the job contract and the
exit codes. Some of the job scripts name the Python package and the vLLM path, which were removed in v0.36.0: those are records
and do not run as they are.

## cards/

The numbers on a model's card, measured on rented GPUs through `runpod/`. `numbers.sh MODEL REVISION LEVEL CLASS...` measures
speed, first-token time and GPU memory on each GPU class and merges them into `cards/<model>-<level>.json` (`merge.py`).
`evals.sh` runs the task benchmarks through `glyd serve` (`eval_run.py`, which needs Inspect AI). `numbers_job.sh` and
`eval_job.sh` are the pod side of those two. Four more launchers (`glm_quality.sh`, `glm_skew.sh`, `nemotron_probe.sh`,
`nemotron_quality.sh`, each with its `_job.sh`) measure one family's quality or routing. The remaining `*_job.sh` files are pod
jobs with no launcher of their own, one check or measurement each (calibration, a quality figure, an expert or offload check);
each header says what it runs and what to upload beside it. A maintainer runs them. `numbers.sh` and `evals.sh` take `--dry-run`,
which starts nothing and prints the plan and its cost.

## matrix/

The release matrix: a fresh install of a release on each GPU class, then `glyd run` for every model and level at a 4k and a 32k
context. `run.sh VERSION` starts one pod a class through `runpod/` (`--dry-run` prints the plan and the cost), `matrix_job.sh` is
the pod side, and `table.py` writes the table into `benchmarks/matrix/VERSION/README.md`. A maintainer runs it after a release's
tag is public.

## hf-prepacked/

A record, with nothing to run: what the 2026-10-06 run measured for the pre-packed models on Hugging Face (`results/`). The
pipeline that made them ran on the Python package, which was removed in v0.36.0. A pre-packed repository is made now by
`glyd-engine ship MODEL LEVEL DIR`; the folder's `README.md` says how.

## oneshot/

The scripts of one release check from 2026-10-14: a one-shot game prompt sent many times, each reply opened in a headless
browser, and helpers for screenshots and a GIF. The folder's `README.md` lists them. The paths inside are one developer's
machines, and two of the scripts (`prep.py`, `run_all.sh`) speak a protocol the server no longer has. Kept as a record: adjust
before any reuse. It needs Node with playwright-core, python3 and a running server.
