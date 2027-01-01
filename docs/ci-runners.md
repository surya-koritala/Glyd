# CI runners

CI (`.github/workflows/ci.yml`, CONTRIBUTING.md) runs on self-hosted runners for Linux and Windows (the owner's PC `glyd-pc`, and the project's own machines
on AWS), for macOS on the owner's Mac (below), and on GitHub's free runners (`ubuntu-latest`, `ubuntu-24.04`, `ubuntu-24.04-arm`, `windows-latest`,
`macos-latest`), which cost nothing for a public repository. macOS runs in the full run (every two hours when main changed, nightly, by hand) and on a pull
request labeled `full-ci` or `platforms`, not on other pull requests. **Never use a larger, paid or GPU-hosted GitHub runner label** (anything with cores,
xlarge or GPU in its name), and add no workflow to a private repository. Keep the Actions caches under the repository's 10 GB: rust-cache keys carry the lock
file's hash, so every `Cargo.lock` change adds a copy of each job's cache; delete the old ones (`gh api -X DELETE repos/OWNER/REPO/actions/caches/ID`, older
duplicates of a key and caches of merged pull requests first) before evictions slow the runs.

## When each check runs

- **A pull request** (not a landing batch): only the checks that read the tree (formatting, clippy, the dependency policy, the versions, the tree's size,
  sign-off, the workflow files, the installers' parse). Its builds and tests run on its landing batch.
- **A landing batch** (a branch `land/...`, opened by the lander): the gate: those checks again, and the tests of the crates the batch reaches
  (`.github/scripts/crates.sh`: a crate's own files, a `Cargo.lock` entry among its dependencies, or a crate it depends on): Build & Test for the root crate,
  the store and glyd-gpu, the engine's tests in parts for the engine, Starlings for its crates; and where the batch touches their files the kernels' compile
  (sm_89 and sm_120), the site, Ibis, the container images, the CPU pack, the signing and the winget manifests. A `Cargo.lock` change reaches the GPU tests and Metal only where
  it changes the engine's dependencies. Where a batch changes Starlings or the cluster's files (`starlings/`, the engine's stage loader
  `glyd-engine/src/dynamic/range.rs`), its gate also runs Starlings' build (clippy of every target, both feature sets) and unit tests on Windows and macOS
  (GitHub's machines, about 7 minutes) and the GPU job's checks of glyd cluster through real engine processes alone (about 9 minutes on a GPU machine that is
  up, plus the engine's build where the batch changes it). Where it changes the engine's download, file or path code (`hub.rs`, `gguf*.rs`,
  `quantized.rs`, `net.rs`, `glyd-net/`, or a `cfg(windows)`/`cfg(unix)` line in a Rust file's diff), it runs the Windows release build's tests of the
  changed modules (GitHub's Windows machine, about 13 minutes: most of it the engine's build).
- **After the merge** (the push a batch's merge makes to main): the slow checks, by the paths main got since its last push whose run passed: the GPU tests
  (left to main's next full run, which has them whole; on the push itself where no timer's run of main began in the last three hours, or a run of main
  failed in them), the engine's tests of minutes (its ignored tests that hold
  a rule, `glyd-engine/tests/after-merge.txt` and `glyd-engine/tests/after-merge-programs.txt`; the job also saves main's incremental build state of the engine, which the gate's engine parts restore on
  GitHub's runners), the recorded plans, the kernels' compile for every architecture and for AMD (HIP), the Metal backend on GitHub's
  macOS and the fuzz targets' build. Each push to main starts its run at once, beside an earlier push's run still going; it reads its changes against the newest earlier
  push whose run passed or is still going, so every commit is in one run's range. The GPU
  job waits for a GPU machine rather than being skipped. A failure opens or adds to the issue "Main: slow checks failing" with the pull requests landed since
  main's last run that passed; the lander stops while it is open. What a batch changes is therefore on main, checked by the gate alone, for the length of one
  such run, and for the GPU tests until the next full run has ended: three hours at most, and always before a release.
- **The full run** (every two hours when main changed, nightly, by hand, `full-ci`): everything, including Windows, macOS and aarch64 Linux. A release needs
  one that passed on its commit.

## The project's own machines (AWS_RUNNERS)

While the repository variable `AWS_RUNNERS` is set (any value), the Linux jobs of `ci.yml` and of Starlings' nightly wait for the project's own machines: the
builds and tests, Checks, its lint and the site for a runner labelled `glyd-aws-heavy`, the seconds-long jobs (`What this run checks`, tree size, sign-off,
the result jobs) for one labelled `glyd-aws-light`. The PC's runners carry both labels and take the jobs while it is on; while it is off an AWS CPU machine
is started for them. The kernels' compile (a CUDA container) and Starlings' gate run on the PC, and on GitHub's runners while the PC is off. Starlings'
nightly has its Windows and aarch64 jobs on the AWS pools while `AWS_PLATFORMS` is `on`. On GitHub's runners stay macOS, the HIP compile and the images
(they need administrator rights), the installers' parse, CodeQL, a fork's pull request and the release's builds. `gh variable delete AWS_RUNNERS` puts the Linux jobs back on
GitHub's runners at the next run: do it where neither machine can run, or the jobs wait.

The AWS machine (one c7i.16xlarge, 64 cores) is started by the owner's tooling when a run waits and the PC is off, boots in about 3 minutes, makes a build of
main for each kind of job on a second disk (XFS with copy-on-write copies), and runs several
runners side by side, each in a mount namespace of its own so that every job's checkout is at the one path the build was made at. A job's target/ is a
copy-on-write copy of that build (`.github/scripts/aws/warm-target.sh`, `GLYD_WARM_COPY`), so it builds only what its change touched, incrementally,
and no job ever sees another's build. The machine ends itself after 30 idle minutes and 12 hours after it starts. No AWS credential is on it; the jobs run
as `runner` without sudo and cannot reach the instance metadata.

## Where each job runs, and the variables that choose

Every route to a self-hosted runner is behind the fork guard (`github.event.pull_request.head.repo.full_name == github.repository`,
`.github/scripts/check-runs-on.sh`): a fork's pull request runs on GitHub's runners. The labels of the PC's runners and of the AWS pools are fixed (the
pools' in `.github/scripts/aws/runners.sh`); the repository variables say only whether a machine is there:

| Variable | Value | What it does |
|---|---|---|
| `CI_RUNNER` | `["self-hosted","glyd-pc","cpu"]` | The PC is in CI. Its builds go to label `ci-cpu` (the PC's four CPU runners, 8 cores and 12 GiB each, and the AWS overflow) while `AWS_CI` is `on`, to these labels (the PC alone) otherwise; the seconds-long jobs to `ci-light` (its two light runners); `Checks` and the site to `aws-linux-x64` (the light runners carry it too, so an AWS machine is started only when both are busy) while `AWS_CI` is `on`, else `ci-light`; the kernels' compile (a container) and Starlings to the PC alone. Unset: all of these on GitHub's runners. Also read by `starlings-ci.yml` and by `release.yml`'s rehearsal. |
| `AWS_CI` | `on` (set by the scaler) | The AWS pools are used: the PC's overflow (`ci-cpu`), `aws-linux-x64`, aarch64 Linux (`aws-linux-arm64`) and Windows (`aws-windows-x64`). `capped` (near a spending cap), `fallback` (no machine could be started) or anything else: the PC's jobs wait for the PC, the platform jobs go to GitHub's runners. |
| `MACOS_RUNNER` | `["self-hosted","glyd-mac"]` | The owner's Mac takes the macOS jobs when a runner with these labels is online at the run's start (`mac-route`). Unset: GitHub's `macos-latest`. |
| `MACOS_FALLBACK` | run ids between spaces (written by the scaler) | A run listed here sends its macOS job to GitHub's `macos-latest`: the scaler lists a run whose `glyd-mac` job waited 10 minutes (the Mac went to sleep), cancels it and runs its failed jobs again. |
| `GPU_TEST_RUNNER` | `["self-hosted","linux","gpu-pool"]` | The GPU tests (`gpu-tests.yml`) and `release.yml`'s install on a GPU: the PC's GPU and the AWS L4 runners started by hand, whichever is free first (the release's job does not queue behind a pull request's GPU job while an L4 runner is up; with none up it waits for the PC's card; the workflow starts no machine). Unset: `GPU_RUNNER`'s machine. |
| `GPU_RUNNER` | `["self-hosted","linux","gpu"]` | The PC's GPU: the speed gate (`task=gpu-bench`) and `release.yml`'s consumer bench, and the GPU jobs where `GPU_TEST_RUNNER` is unset. Unset: no GPU job runs (`task=gpu` and `task=gpu-bench` fail and say so). |
| `SCALER_RUNNER` | `["self-hosted","scaler"]` | `runners.yml`'s scaler loop, on the PC's one scaler runner. Unset: GitHub's `ubuntu-latest`. |

The AWS pools' own settings (`AWS_SCALER`, `AWS_OVERFLOW_AFTER`, `AWS_MAX_MACHINES`, `AWS_MAX_POOL`, the caps, the images, `AWS_CI_CPU_TYPE`) are the
scaler's, in `runners.yml`. `GPU_RUNNER_ARCHS` is not set; only `release.yml`'s consumer bench reads it (default 89): the GPU jobs of `ci.yml` build for sm_89,
the PC's and the L4s' architecture.

What still runs on GitHub's runners for a same-repository pull request, and why: HIP's compile (it installs ROCm with sudo, which the project's runners do
not give), the installers' parse (PowerShell's parser), the container images (Docker, and arm64 machines), the CPU pack (its action installs Python, and a
pack makes room on the disk with sudo), the signing check, the winget manifests, Ibis and the fuzz targets (a job a target, on the pinned nightly compiler);
each only where a change touches its files; and `mac-route` on a full run (seconds, at the run's start, when the light runners are busy with Checks and the site). On a push or a timer also the rolling issues' jobs and the new releases' check.

## The AWS runners

`runners.yml`'s scaler job (`.github/scripts/aws/runners.sh`, a pass a minute) starts a machine for each job queued for a pool and the machine ends itself
after 10 minutes with no job, or 6 hours after it starts; spot first, on-demand where there is no spot. The scaler is one loop: each run passes for 25
minutes and starts the next; a timer every 30 minutes (a seconds-long job on GitHub's runner, `Runners (is the scaler on)`) starts it again where it stopped,
and otherwise ends at once. Pools: `aws-linux-x64`, `aws-ci-cpu` (label `ci-cpu`)
and `aws-linux-arm64` (Ubuntu 24.04, the project's image with main built) and `aws-windows-x64` (Windows Server 2022 with Visual Studio's C++ build tools,
Git, LLVM and rustup). A `ci-cpu` job gets a machine only after it has waited `AWS_OVERFLOW_AFTER` seconds, so the PC, which costs nothing, takes it first.
The scaler counts what the AWS account spends (`AWS_CI_LEDGER`) and sets `AWS_CI` to `capped` near the caps (`AWS_CAP_MONTH` for all of the project's AWS
use, `AWS_CAP_CI_MONTH` and `AWS_CAP_DAY` for CI's machines): new jobs then go to GitHub's runners (the PC's to the PC), and a job already waiting for a pool
that will get no machine is cancelled and run again there. The ledger counts every running machine by its `Project` tag, and each day also takes Cost
Explorer's figure for the account and for `Project=glyd-ci` when that is higher; a scaler pass that cannot read the ledger writes nothing, and each write
keeps the higher of each day's counts. `runners.yml`'s image job builds the Linux runners' image every night (`.github/scripts/aws/image.sh`). A spot machine
taken back by AWS fails the job it was running: run that job again. Everything AWS off: `gh variable set AWS_SCALER --body off` and `gh variable set AWS_CI
--body off`; the PC's overflow alone off: `gh variable set AWS_OVERFLOW_AFTER --body 86400`.

## The owner's Mac

The macOS jobs run on the owner's Mac (a self-hosted runner, `glyd-mac-1`, labels `self-hosted`, `macOS`, `ARM64`, `glyd-mac`; it runs as his own user, as a
low-priority service with `CARGO_BUILD_JOBS=4` and `RUST_TEST_THREADS=4`) when the repository variable `MACOS_RUNNER` names its labels
(`["self-hosted","glyd-mac"]`), a runner with those labels is online at the run's start, and the run is not a fork's pull request; otherwise on GitHub's
`macos-latest`. `ci.yml`'s `mac-route` job decides, with the secret `GH_RUNNER_TOKEN` (the workflow's own token cannot list runners); deleting the
variable sends the jobs back to GitHub's at the next run. A job there gets its own home, tool cache, cache and temp folder under the runner's temp folder and
a PATH of the system's folders alone, a fixed list (`.github/actions/pc-job`), its first step after that stops it if `HOME` is still his
(`.github/scripts/own-home.sh`), and target/ is kept per kind of job outside the checkout (`_work/_glyd-target/{main|pr}/NAME`, started over past 15 GB).
A Mac that goes to sleep after the route was decided leaves its job queued: when it has waited 10 minutes and nothing else of the run is queued or running
(but `Full tier` and `CI result`, which wait for it), the scaler adds the run's id to `MACOS_FALLBACK` (the last 20), cancels the run and, once it has
ended, runs its failed jobs again; the macOS job of a run listed there goes to GitHub's `macos-latest`. A run is moved once.

## Merging

Main is protected: `CI result`, `Tree size` and `signoff` are required, for admins too: `--admin` bypasses nothing. The branch need not be up to date. Merge with
`gh pr merge <N> --squash --auto` (it merges when the required checks pass); do not run `gh pr update-branch` first, which only starts another CI run. If main
breaks after a merge, fixing it comes first. GitHub's merge queue needs an organization-owned repository, so there is none; `ci.yml` already runs for
`merge_group`, to be ready if the repository moves to one.

## What can land on glyd-pc

| Jobs of `ci.yml` (and others) | Runners | Container |
|---|---|---|
| `gpu` (the GPU tests, `gpu-tests.yml`: two jobs side by side, each on a machine of its own), and `release.yml`'s install on a GPU | `GPU_TEST_RUNNER`'s pool, the PC's GPU runner among them | CUDA devel image, `--gpus all` and the GPU's device files by name (else a systemd reload on the machine, as its daily package upgrade does, takes the GPU from a running job), memory capped |
| `gpu-bench` (by hand), and `release.yml`'s consumer bench | `GPU_RUNNER` (the PC's GPU runner) | the same, capped |
| `codec`, `engine`, `plans`, `engine-release`, `msrv` | the PC's four CPU runners (`ci-cpu`; 8 cores and 12 GiB each, systemd's limits) | none (on the host: `.github/actions/pc-job` gives each its own home, 8 cargo jobs, and the engine's tests as many at once as 12 GiB holds) |
| `changes`, `check`, `site`, `tree`, `signoff`, `gate`, `full`, `result`, `main-state`, `site-deploy` | the PC's two light runners (`ci-light`; 4 cores and 8 GiB each) | none |
| `kernels`, `starlings`; `starlings-ci.yml`'s Linux jobs; `release.yml`'s rehearsal of the Linux x86_64 builds | the PC's CPU runners (`CI_RUNNER`) | `kernels`: CUDA 13.0.3 devel image, `--memory=28g --memory-swap=28g`, nvcc processes limited to 2 |

A release's own builds run on GitHub's machines only (`release.yml`).

## Rules for a job that can run there

- **A memory cap on every container** (`options: --memory=28g --memory-swap=28g`): on Nov 20 `ptxas` in an uncapped CUDA container, with five CUDA containers up at
  once, took the machine down with a global out-of-memory. The PC has 60 GB; 28 GB leaves room for a second job and the system.
- **Bound the parallelism inside it** (`CARGO_BUILD_JOBS`, `xargs -P`, nvcc's `--threads`): one job must not take all 32 threads.
- **One job a runner.** A runner service runs one job at a time, within its systemd limits (`CPUQuota`, `MemoryMax`, no swap). Nothing in a workflow may
  start build containers in parallel (no `docker run &`). The runners: `systemctl --user list-units 'glyd-ci-*'` and `ls ~/actions-runners`.
- **Benchmarks.** CI load disturbs them: a benchmark reads `uptime` first and waits for a quiet machine; GPU measurements by hand take `~/glyd-scratch/gpu.lock`.
- **Never for a fork.** Every route above has the same-repository guard.

## Stopping and starting the runners

On glyd-pc, as the owner (the runners are user services; lingering keeps them up after logout):

```
systemctl --user list-units 'glyd-ci-*'      # which are running
systemctl --user stop 'glyd-ci-*'            # stop them all (a job in progress is cancelled)
systemctl --user start 'glyd-ci-*'
```

To take the PC out of CI without stopping anything, unset the variables: `gh variable delete CI_RUNNER` (the Linux jobs go back to GitHub's runners on
the next run) and `gh variable delete GPU_RUNNER` and `GPU_TEST_RUNNER` (no GPU job runs).

## The disk

A job on glyd-pc leaves its caches there (`glyd-ci-cache`, the Docker volume the GPU jobs mount, and the runner's work folder), and the disk filled once
("No space left on device", Nov 19). Check it before a long run: `df -h /` and `docker system df`. Cleaning is the owner's to name; the usual candidates,
in order of size, are `docker system df -v` (unused images of the old CUDA versions), the runner's `_work` folders and the Hub cache under `~/.cache/huggingface`.

## GPU jobs after a kernel change

A kernel update on glyd-pc needs the NVIDIA module built for it before the GPU jobs can run: until then they fail at the driver (`nvidia-smi`), which is the
machine's state and not a code failure.
