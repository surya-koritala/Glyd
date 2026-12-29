# Contributing

Two rules above all: nothing may fail to read back what an earlier version wrote, and every claim about speed, size or
quality is a measurement someone can repeat. Open an issue before anything beyond a small fix. Security problems go to
[SECURITY.md](SECURITY.md), not a public issue.

New here? Issues labeled [good first issue](https://github.com/surya-koritala/Glyd/labels/good%20first%20issue) are small and say
which files to start in. The labels are listed in [docs/labels.md](docs/labels.md). Questions about an issue go in the issue; other questions, ideas and
help with using Glyd go in [Discussions](https://github.com/surya-koritala/Glyd/discussions).

## Build

```bash
cargo build --release --workspace                      # codec, store, packer, engine (no nvcc: engine without CUDA kernels), Starlings
NVCC=/usr/local/cuda/bin/nvcc GLYD_ENGINE_ARCHS="89" \
  cargo build --release -p glyd-engine                 # engine with kernels for one GPU arch (CUDA 12.8+)
bash gpu/build_lib.sh target/gpu                       # GPU library (libglyd_gpu_cudaN.so): what `foldcheck` compares the engine's kernels with (GLYD_GPU_LIB=PATH); a CUDA build of the engine loads none
GLYD_HIP=1 cargo build --release -p glyd-engine        # AMD's GPUs alone (ROCm hipcc); GLYD_HIP=also: beside NVIDIA's
cargo build --release -p starlings-cli                  # cluster: target/release/starlings (Starlings is in the workspace; edition 2024, rustfmt defaults)
```

## Test

| What | Command | Needs |
| :--- | :--- | :--- |
| Codec, store, packer, engine host code, Starlings | `cargo test --release --workspace` | CPU; IPv6 loopback and `systemd-analyze` for a few of Starlings' tests |
| Engine release feature set | `cargo test --release -p glyd-engine --no-default-features` | CPU |
| Starlings alone | `cargo test --locked -p starlings-protocol -p starlings-core -p starlings-adapters -p starlings-cli -p starlings-security` | CPU; IPv6 loopback and `systemd-analyze` for a few tests |
| Engine on a GPU | `glyd-engine check`, `kcheck`, `kindcheck`, `logitscheck`, `usercheck`, `bench` (development build) | NVIDIA GPU |
| GPU jobs on rented machines | `glyd-engine/jobs/*.sh`, `tools/runpod/` | see the scripts' headers |

## What CI runs today

One workflow, `.github/workflows/ci.yml` (named CI), and one run of it for each pull request, each push to main and each timer: nothing else starts on
them. Besides it `.github/workflows/` holds only `release.yml` (a version tag, or by hand), `runners.yml` (the AWS runners' scaler and their nightly image),
Starlings' two workflows, and the pieces `ci.yml` and `release.yml` call (`gpu-tests.yml`, `release-gpu.yml`); `.github/scripts/check-one-ci.sh` fails any
other file, and any trigger of another file that a pull request or a push would start. The job `changes` decides what a run checks:

- **A pull request** (and a push to main, which is never cancelled): the gate. `Checks` (rustfmt, `cargo clippy -D warnings` over the workspace and the
  engine's release feature set, the WebAssembly build, cargo-deny, Versions agree, the tree's size, every commit's sign-off, and the workflow files: the
  one-workflow rule, the fork guard, the scaler's and the result check's self-tests, actionlint; each a step that fails with its own message), Build & Test
  (the codec, the store and the `glyd-gpu` crate: tests, regression floors, C ABI, a CLI round trip) and the engine's host tests on Linux x86_64 (three
  jobs side by side, as many tests at once as each runner's memory holds). Where a change touches their files: the recorded plans (`plan.rs`, `sizes.rs`,
  `costs.rs`, `machine.rs` or their fixtures), the kernels' compile (nvcc for sm_89 and sm_120; every architecture and
  HIP once it is on main), the installers, the site (deployed by a push to
  main), the container images, the CPU pack, the release signing, the winget manifests, Ibis, the fuzz targets that read a changed parser (a minute each),
  Starlings; on a push to main that changes the engine, the GPU tests. A pull request that changes only docs or benchmarks skips the builds and reports in
  seconds; an ordinary one in under 10 minutes.
- **The timers** (UTC): at 23 minutes past every even hour but 4 the full run when main has changed since its last one; nightly the full run, every fuzz
  target for ten minutes and the check of the new releases on the Hub (the issue "New releases: what loads"), from three timers (04:47, 05:41 and 07:53, as
  GitHub drops or delays a timer now and then): the first of them that GitHub runs does it, and the later ones are two-hourly timers' runs.
- **The full run** (the timers, `gh workflow run ci.yml --ref main [-f commit=<commit>]`, which no push stops, and a pull request labeled `full-ci`): the
  gate; Windows x86_64, Linux aarch64 and macOS arm64 once each in the release build (compile and unit tests), from the run's start; after the gate Minimum
  Rust version (1.89) and the engine's release-build tests; the recorded plans, both kernel compiles, the site, the signing check and Ibis. `Full tier`
  passes when all of it did, and a release needs a run whose `Full tier` passed on its commit (`scripts/release_ready.sh`, `release.yml`).
- **Labels** (add them before you push: adding a label starts no run): `full-ci` the full run, `platforms` the three systems alone, `gpu` the GPU tests
  (a pull request from this repository only).
- **By hand** (`gh workflow run ci.yml --ref <ref> -f task=<task>`; a task runs its own jobs and nothing else): `full` (the default), `site` (the site
  built from main and deployed; `release.yml` runs it after a release), `gpu` (`-f model=ORG/NAME:LEVEL`), `gpu-bench` (the speed gate on the project's
  GPU, by hand only), `cpu-pack` (`-f model -f revision -f mode=plan|pack -f layout`), `fuzz` (`-f seconds=3600 -f targets="gguf json"`).

**What a pull request no longer proves before it merges** (unless labeled `full-ci`): Windows, macOS and aarch64 Linux, the release build's
tests, the minimum Rust version, and the recorded plans outside the planner's files. A break there is found on main within two hours and always
before a release: a failed gate on a push to main, or a failed full run of main, opens or updates the one issue "Main: slow checks failing" (the
gate's names the two latest merges, since two pull requests that passed apart can fail together; the full run's the commits since the last one that
passed), and every open pull request's run warns "main is red since ..." until the gate is green again. Fixing main comes first.

**Where jobs run** (`docs/ci-runners.md`): the builds on the owner's PC (four CPU runners, and a machine of the project's on AWS started for a job that
waited), the seconds-long jobs, `Checks` and the site on the PC's two light runners (or an AWS machine), aarch64 Linux and Windows on the project's AWS
machines, macOS on the owner's Mac when it is online at the run's start, the GPU tests on the PC's GPU (and the AWS L4s when they are up). GitHub's
runners take a fork's pull request, everything while the AWS runners are off, macOS while the Mac is off, and the jobs that need what only they have
(HIP's compile installs ROCm with sudo; the installers' parse needs PowerShell; the container images, Docker and an arm64 machine; the CPU pack, Python and
sudo for its disk; the signing check, the winget manifests, Ibis and the fuzz targets, run where they change).

**`CI result` is the check to require** (with `Tree size` and `signoff`, which report two steps of `Checks`): it passes when every job it waits for
succeeded, or was skipped by design (a path rule, a label, a task); a job cancelled, never run or skipped because one it needs did not pass fails it
(`.github/scripts/ci-result.sh`, which `Fast gate` and `Full tier` run too). A pull request merges on it, with no need to be up to date with main
(`gh pr merge <N> --squash --auto`). Main is protected and the rules apply to admins too (no `--admin` bypass).

The GPU tests (`gpu-tests.yml`) build the engine for sm_89, run its kernel checks, ibm-granite/granite-4.2-3b end to end (the client checks on it at the
kestrel level), and every family's checks on small random models of its layout made in the job (logits, several users at once, the lossy levels, the
expert cache), in two jobs side by side on the GPU pool, each building and running half of the checks by time (`.github/scripts/gpu-parts.sh` holds
every check to a part). That covers one GPU architecture and one released model: other releases, other GPUs and multi-GPU runs are tested by hand (the table above).

## What a change must show

- **Correctness.** Round trips byte-exact; format changes keep old files readable (a test reading files the released
  version wrote, in `tests/data/legacy/`, and the format in `docs/codec/spec.md`). A new model or kernel comes with a logits
  test against the CPU reference.
- **Speed, size, quality.** Before and after on the same machine, with the command: `glyd-engine bench` (docs/bench.md), `costs`, `rates`
  for the engine; `examples/bench_suite.rs`, `scripts/bench_versions.sh` for the codec. Results go in `benchmarks/`.
- **Scope.** One change per pull request; code that reads like the code around it.
- **Changelog.** A user-facing change adds its entry as a new file, `changelog.d/<slug>.md`, not an edit of CHANGELOG.md
  ([changelog.d/README.md](changelog.d/README.md)); the release puts the entries together.

## What a release may change

[docs/stability.md](docs/stability.md) lists every command, flag, config key, variable, exit code, HTTP route, C and Rust name and format a user can build on,
each marked stable, new, experimental or deprecated. `cargo xtask surface` writes it from the program's own definitions; a name is stable unless `MARKS` in
`xtask/src/surface.rs` says otherwise, so mark a new one there where it may still change.

- **A patch release** (0.45.1) fixes. It takes nothing away, and changes nothing stable or new.
- **A minor release** (0.46.0) may add, may change what is new or experimental, and may take away what has been deprecated for long enough.
- **Deprecating something stable**: mark it `Deprecated("X.Y.0")` in `MARKS`, with the minor release that will say it first, begin a flag's text with
  `deprecated since X.Y.0` and what to use instead, and name it in the changelog. It works as before in that minor release and the next one, and may go in the
  one after: deprecated in 0.46.0, gone in 0.48.0 at the earliest.
- **Experimental**: may change or go in any release.
- **Formats**: a file or a pack that a release wrote is read by every later one. A format is never deprecated; a change to one is a new version of it. Where
  the engine no longer runs a pack's format, the model is packed again from its release ([which ones](docs/stability.md#formats)).
- **Fixes** go into the latest release only, security fixes too ([SECURITY.md](SECURITY.md)). No older release is patched: upgrading is the fix.

CI holds a change to this (`cargo xtask surface --check`, in `scripts/check_tree.sh`): a stable name of the last release, `docs/surface-released.txt`, that is
gone or takes something else fails, unless it was deprecated as above. What a route answers is held by `scripts/release_skew_check.sh`
([RELEASING.md](RELEASING.md#two-releases-side-by-side)).

## Adding a model

A model is added by its kind and its family, not one by one: a model of a family that is there runs with no code of its own.

1. Describe the architecture from its `config.json` as layer kinds and weight names (`glyd-engine/src/runtime/describe.rs`), and lower it to the
   executor's operations (`glyd-engine/src/dynamic/lower.rs`). The executor's one loader (`Dyn::new_placed`) reads the weights from that description, so a family adds no loader.
2. Add or reuse the CPU reference of each layer kind (`glyd-engine/src/runtime/reference/`; `glyd-engine kindcheck` holds the kernels to it).
3. Test logits against the reference and greedy tokens against the original checkpoint.
4. Give the family its row in `glyd-engine/src/support.rs` (its levels, where its weights may go, how the planner sizes it) and its architecture names in `glyd-engine/src/runtime/config.rs`; `glyd-engine supports`
   then runs it, and `costs` and `bench` measure it.

## Results

A benchmark or measurement goes in `benchmarks/<run>/` as a summary (`README.md`) and the scripts that made it. Raw outputs
(logs, per-tensor JSON, CSV) stay out of git; CI refuses data files over 64 KB (`scripts/check_tree.sh`, `benchmarks/README.md`).

## Commits and licensing

Every commit carries `Signed-off-by: Your Name <you@example.com>` (`git commit -s`), certifying the
[Developer Certificate of Origin 1.1](DCO): you wrote the change or have the right to submit it under the project's
license. Contributions are licensed under the Apache License 2.0 ([LICENSE](LICENSE)), the license the project ships under;
there is no separate contributor agreement. Contributions made before 2026-11-19 were made under an earlier contributor
license agreement (in the git history). See [NOTICE](NOTICE) for earlier releases.

## Conduct

Everyone taking part follows the [code of conduct](CODE_OF_CONDUCT.md).
