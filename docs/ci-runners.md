# CI runners

CI here runs on self-hosted runners for Linux and Windows (the owner's PC `glyd-pc`, and the project's own machines on AWS), for macOS on the owner's Mac
(below), and on GitHub's free runners (`ubuntu-latest`, `ubuntu-24.04`, `ubuntu-24.04-arm`, `windows-latest`, `macos-latest`), which cost nothing for a public
repository. macOS runs in the full run (every two hours when main changed, nightly, by hand) and on a pull request labeled `full-ci` or `platforms`, not on other pull requests. **Never use a larger, paid or GPU-hosted GitHub runner label**
(anything with cores, xlarge or GPU in its name), and add no workflow to a private repository. Keep the Actions caches under the repository's 10 GB:
rust-cache keys carry the lock file's hash, so every `Cargo.lock` change adds a copy of each job's cache (about 2 GB in all); delete the old ones
(`gh api -X DELETE repos/OWNER/REPO/actions/caches/ID`, older duplicates of a key and caches of merged pull requests first) before evictions slow the runs.

## The AWS runners

`runners.yml`'s scaler job (`.github/scripts/aws/runners.sh`, a pass a minute) starts a machine for each job queued for a pool and the machine ends itself
after 10 minutes with no job, or 6 hours after it starts; spot first, on-demand where there is no spot. Pools: `aws-linux-x64` and `aws-linux-arm64` (Ubuntu 24.04) and
`aws-windows-x64` (Windows Server 2022 with Visual Studio's C++ build tools, Git, LLVM and rustup). A job goes to a pool when the pool's repository
variable names it (`LINUX_X64_RUNNER`, `LINUX_ARM64_RUNNER`, `WINDOWS_RUNNER`, a label list such as `["self-hosted","aws-linux-x64"]`), `AWS_CI` is `on`
and the run is not a fork's pull request; otherwise it runs on GitHub's runner as before. Deleting a pool's variable sends its jobs back to GitHub's
runners at the next run. The scaler counts what the AWS account spends (`AWS_CI_LEDGER`) and sets `AWS_CI` to `capped` near the caps (`AWS_CAP_MONTH` for all of the
project's AWS use, `AWS_CAP_CI_MONTH` and `AWS_CAP_DAY` for CI's machines): new jobs then go to GitHub's runners, and a job already waiting for a pool that will get no machine is cancelled and run
again there. The ledger counts every running machine by its `Project` tag, and each day also takes Cost Explorer's figure for the account and for
`Project=glyd-ci` when that is higher; a scaler pass that cannot read the ledger writes nothing, and each write keeps the higher of each day's counts, so the
month's figure only grows. `runners.yml`'s image job builds the Linux runners' image every night (`.github/scripts/aws/image.sh`). Where
`CI_POOL_RUNNER` names the label the PC's CPU runners and the AWS x86_64 runners share (`["self-hosted","ci-cpu"]`), the PC's jobs go to
whichever is free, and an AWS machine is started for one only after it has waited 2 minutes. A spot machine taken back by AWS fails the job it was
running: run that job again.

## The owner's Mac

The macOS jobs run on the owner's Mac (a self-hosted runner, `glyd-mac-1`, labels `self-hosted`, `macOS`, `ARM64`, `glyd-mac`; it runs as his own user, as a
low-priority service with `CARGO_BUILD_JOBS=4` and `RUST_TEST_THREADS=4`) when the repository variable `MACOS_RUNNER` names its labels
(`["self-hosted","glyd-mac"]`), a runner with those labels is online when the gate has passed, and the run is not a fork's pull request; otherwise on GitHub's
`macos-latest`. `ci.yml`'s `mac-route` job decides, with the secret `GH_RUNNER_TOKEN` (the workflow's own token cannot list runners); deleting the
variable sends the jobs back to GitHub's at the next run. A job there gets its own home, tool cache, cache and temp folder under the runner's temp folder and
a PATH of the system's folders alone, a fixed list (`.github/actions/pc-job`), its first step after that stops it if `HOME` is still his
(`.github/scripts/own-home.sh`), and target/ is kept per kind of job outside the checkout (`_work/_glyd-target/{main|pr}/NAME`, started over past 15 GB;
three kinds, so at most 90 GB). A Mac that goes to sleep after the route was decided leaves its job queued: when it has waited 10 minutes and nothing
else of the run is queued or running (but `Full tier` and `CI result`, which wait for it), the scaler adds the run's id to the repository variable `MACOS_FALLBACK` (run ids, space-separated,
the last 20), cancels the run and, once it has ended, runs its failed jobs again; the macOS job of a run listed there goes to GitHub's `macos-latest`. A
run is moved once.

## Merging

Main is protected: `CI result`, `Tree size` and `signoff` are required, for admins too: `--admin` bypasses nothing. The branch need not be up to date. Merge with
`gh pr merge <N> --merge --auto` (it merges when the required checks pass); do not run `gh pr update-branch` first, which only starts another CI run. If main breaks
after a merge, fixing it comes first. GitHub's merge queue needs an organization-owned repository, so there is none; `ci.yml` (with `Tree size` and `signoff`) already runs for
`merge_group`, to be ready if the repository moves to one. The GPU workflows do not run for it (they are not required, and glyd-pc runs one job at a time).

## What can land on glyd-pc

| Workflow | Jobs | Routed by | Container |
|---|---|---|---|
| `ci.yml`'s `gpu` and `gpu.yml` by hand (both call `gpu-tests.yml`) | the GPU tests | `vars.GPU_TEST_RUNNER`, else `vars.GPU_RUNNER` (`["self-hosted","linux","gpu"]`) | CUDA devel image, `--gpus all`, memory capped |
| `gpu-bench.yml` | the engine's benchmark gate | `vars.GPU_RUNNER` | the same, capped |
| `ci.yml` | the Linux jobs (`check`, `codec`, `rust`, `engine`, `plans`, `engine-release`, `msrv`, `starlings`) | `vars.CI_RUNNER`, same-repository pull requests and pushes only (never a fork); unset: GitHub's | none (they run on the host: `.github/actions/pc-job` gives each its own home and limits cargo to 8 jobs) |
| `starlings-ci.yml` | Linux x86_64 core jobs | `vars.CI_RUNNER`, same guard | none (`CARGO_BUILD_JOBS=8`) |
| `ci.yml`'s `kernels` (the full run, and a change of the kernels) | nvcc compile of the engine's kernels | `vars.CI_RUNNER`, same guard | CUDA 13.0.3 devel image, `--memory=28g --memory-swap=28g`, nvcc processes limited to 2 |

Everything else (`gpu-check-bundle.yml`, `release*.yml`, `python.yml`, the CUDA 12.8 release jobs, Windows, macOS, arm64) runs on GitHub's machines and cannot
land on glyd-pc. `CI_RUNNER` is not set today, so the first three rows' Linux jobs are on GitHub's runners; only `GPU_RUNNER` points at glyd-pc.

## Rules for a job that can run there

- **A memory cap on every container** (`options: --memory=28g --memory-swap=28g`): on Nov 20 `ptxas` in an uncapped CUDA container, with five CUDA containers up at
  once, took the machine down with a global out-of-memory. The PC has 60 GB; 28 GB leaves room for a second job and the system.
- **Bound the parallelism inside it** (`CARGO_BUILD_JOBS`, `xargs -P`, nvcc's `--threads`): one job must not take all 32 threads.
- **One job at a time.** A runner service runs one job at a time, so one runner service per kind of job is the rule. Nothing in a workflow may start build
  containers in parallel (no `docker run &`, no matrix that fans out on `glyd-pc`). Check that only one is registered:
  `systemctl --user list-units 'actions.runner*'` and `ls ~/actions-runners`.
- **Benchmarks.** CI load disturbs them: a benchmark reads `uptime` first and waits for a quiet machine; GPU measurements by hand take `~/glyd-scratch/gpu.lock`.
- **Never for a fork.** Every route above has the same-repository guard.

## Stopping and starting the runners

On glyd-pc, as the owner (the runners are user services; lingering keeps them up after logout):

```
systemctl --user list-units 'actions.runner*'      # which are running
systemctl --user stop 'actions.runner*'            # stop them all (a job in progress is cancelled)
systemctl --user start 'actions.runner*'
```

To take the PC out of CI without stopping anything, unset the variables: `gh variable delete CI_RUNNER` (the Linux jobs go back to GitHub's runners on
the next run) and `gh variable delete GPU_RUNNER` (the GPU workflows then do not run at all).

## The disk

A job on glyd-pc leaves its caches there (`glyd-ci-cache`, the Docker volume the GPU jobs mount, and the runner's work folder), and the disk filled once
("No space left on device", Nov 19). Check it before a long run: `df -h /` and `docker system df`. Cleaning is the owner's to name; the usual candidates,
in order of size, are `docker system df -v` (unused images of the old CUDA versions), the runner's `_work` folders and the Hub cache under `~/.cache/huggingface`.

## GPU jobs after a kernel change

A kernel update on glyd-pc needs the NVIDIA module built for it before the GPU jobs can run: until then they fail at the driver (`nvidia-smi`), which is the
machine's state and not a code failure.
