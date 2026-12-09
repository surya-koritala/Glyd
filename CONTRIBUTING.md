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
GLYD_HIP=1 cargo build --release -p glyd-engine        # AMD RDNA 3/4 (ROCm hipcc)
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

A pull request and a push to main start one run of one workflow, `.github/workflows/ci.yml` (named CI), and nothing else
(`.github/scripts/check-one-ci.sh` fails a workflow file that would start on them); its timers start the full runs. Besides it only the release
workflows (a version tag, a published release, by hand), the runner scaler and the by-hand workflows start; Starlings' two workflows are their own.
`ci.yml` has two levels:

- **The gate**, on every pull request, merge-queue entry and push to main (never cancelled on main; about 10 minutes): `Checks` (rustfmt,
  `cargo clippy -D warnings` over the workspace and the engine's release feature set, the WebAssembly build, cargo-deny, Versions agree, the tree's
  size, every commit's sign-off, and the workflow files: actionlint, the fork guard, the scaler's self-test and the one-workflow rule, each a step that
  fails with its own message), Build & Test (the codec and store tests, regression floors, C ABI, a CLI round trip), the `glyd-gpu` crate's tests and
  the engine's host tests on Linux x86_64 (three jobs side by side). Where a change touches their files: the recorded plans (`glyd-engine/src/plan.rs`,
  `sizes.rs`, `costs.rs`, `machine.rs` or their fixtures), the kernels' compile (nvcc for sm_80 to sm_120, and HIP), the installers, the site (deployed
  from main), the container images, the CPU pack, the release signing, the winget manifests, Ibis, the fuzz targets that read a changed parser (a
  minute each), Starlings, and the GPU tests (below). A pull request that changes only docs or benchmarks skips the code jobs and reports in seconds.
- **The full run**, every two hours when main has changed since its last one, nightly, by hand (`gh workflow run ci.yml --ref main -f
  commit=<commit>`, which no push stops: a release's commit is tested so right after its pull request merges) and on a pull request labeled
  `full-ci` (add the label before you push: adding it starts no run): the gate, then Windows x86_64, Linux aarch64 and macOS arm64 once each in the
  release build (compile and unit tests), Minimum Rust version (1.89), the recorded plans, the engine's release-build tests, both kernel compiles, the
  site, the signing check and Ibis; nightly also every fuzz target for ten minutes and the check of the new releases on the Hub. `Full tier` passes
  when all of it did, and a release needs a run whose `Full tier` passed on its commit (`scripts/release_ready.sh`). The label `platforms` runs the
  three systems' job alone.

**What a pull request no longer proves before it merges** (unless labeled `full-ci`): Windows, macOS and aarch64 Linux, the release build's
tests, the minimum Rust version, and the recorded plans outside the planner's files. A break there is found on main within two hours and always
before a release: a failed gate on a push to main, or a failed full run of main, opens or updates the one issue "Main: slow checks failing" (the
gate's names the two latest merges, since two pull requests that passed apart can fail together; the full run's the commits since the last one that
passed), and every open pull request's run warns "main is red since ..." until the gate is green again. Fixing main comes first.

**`CI result` is the check to require** (with `Tree size` and `signoff`, which report two steps of `Checks`): it passes when the gate passed and
every other job that ran passed. A pull request merges on it, with no need to be up to date with main (`gh pr merge <N> --merge --auto`). Main is
protected and the rules apply to admins too (no `--admin` bypass). The Linux and Windows jobs run on self-hosted runners (the owner's PC, and the
project's own machines on AWS, started for each queued job), on GitHub's runners when those are off or for a fork's pull request; macOS on the owner's
Mac where `MACOS_RUNNER` is set and it is online, else on GitHub's (`docs/ci-runners.md`). By hand only: `fuzz.yml` (longer fuzzing), `cpu-pack.yml`
(a pack on the CPU), `gpu.yml` (the GPU tests), `gpu-bench.yml` (the speed gate).

GPU tests (`gpu-tests.yml`, a job of `ci.yml`, and `gpu.yml` by hand) run on the self-hosted machines `vars.GPU_TEST_RUNNER` names (`tools/ci/setup-gpu-runner.sh` registers
an Ubuntu machine's GPU). They run on pushes to main that touch `glyd-engine/`, `gpu/`, `glyd-gpu/`, `tests/clients/`, the lockfile or the job's own scripts, on a
pull request from this repository labeled `gpu` (label it before you push), and by hand, never for a fork. They build the engine for sm_89 (set
`vars.GPU_RUNNER_ARCHS` for another GPU), run its kernel checks, ibm-granite/granite-4.2-3b end to end (the client checks on it at the kestrel level), and every family's checks on small random models of its
layout made in the job (`gpu-tests.yml`: logits, several users at once, the lossy levels, the expert cache). That covers one GPU
architecture and one released model: other releases, other GPUs and multi-GPU runs are tested by hand (the table above). `gpu-cloud.yml` starts a cloud instance for a run you ask for; it never runs by itself.

## What a change must show

- **Correctness.** Round trips byte-exact; format changes keep old files readable (a test reading files the released
  version wrote, in `tests/data/legacy/`, and the format in `docs/codec/spec.md`). A new model or kernel comes with a logits
  test against the CPU reference.
- **Speed, size, quality.** Before and after on the same machine, with the command: `glyd-engine bench` (docs/bench.md), `costs`, `rates`
  for the engine; `examples/bench_suite.rs`, `scripts/bench_versions.sh` for the codec. Results go in `benchmarks/`.
- **Scope.** One change per pull request; code that reads like the code around it.
- **Changelog.** A user-facing change adds its entry as a new file, `changelog.d/<slug>.md`, not an edit of CHANGELOG.md
  ([changelog.d/README.md](changelog.d/README.md)); the release puts the entries together.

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
