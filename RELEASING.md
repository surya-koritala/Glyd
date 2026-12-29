# Releasing Glyd

One version number, `X.Y.Z`, for everything a release ships. No other numbering anywhere: no per-model repos with their own
versions, no separate model versions.

| Where | What carries X.Y.Z |
|---|---|
| GitHub, surya-koritala/Glyd | tag `vX.Y.Z` and a release page with its 76 files (36 of them packages of GPU kernels) |
| PyPI | `glyd` X.Y.Z (a wheel of the glyd program for each platform) |
| GitHub Container Registry | `ghcr.io/surya-koritala/glyd:X.Y.Z` (the engine) and `:X.Y.Z-cpu`, amd64 and arm64 |
| Homebrew | surya-koritala/homebrew-glyd formula X.Y.Z |
| winget | `Glyd.Glyd` X.Y.Z, a pull request to microsoft/winget-pkgs |
| Site | the guide at `/guide/vX.Y.Z/`; getglyd.com's install.sh and install.ps1, the tag's byte for byte |
| Hugging Face | nothing, as a rule: a release makes no `glyd/*` model repository (below) |

No model repository is made as a routine part of a release (the owner's decision, 2026-12-04). The engine reads a model's own release
from its publisher (`glyd run ORG/NAME`) and packs a lossy level on the user's machine, once. The `glyd/*` repositories that exist stay up.
A very large model may still be packed ahead for users, case by case, when the owner says so: its repo `glyd/<model>-<level>` gets tag
`vX.Y.Z`, its card says "Glyd X.Y.Z or newer", and it passes `glyd verify` before the release.

## The pipeline

`.github/workflows/release.yml` is the release, in two runs of the same file on the same commit. A failed job is re-run in the same run
(`gh run rerun RUN --failed`); nothing before it is done again.

**The candidate** (`-f task=candidate`, by hand on the release's branch before the tag, beside CI's full run) builds the release's files
with its real version, everything compiled anew on GitHub's machines, signs them, checks them and installs them as users do; its publishing jobs
are dry runs. **The tag's run** publishes those files and builds none: it goes from **plan** to **promote** to **sign**.

1. **plan**: the tag is on main or a `release-*` branch, spelled `vX.Y.Z` (an rc `vX.Y.ZrcN`), its version files say it, and CI's full
   run passed on its commit (`.github/scripts/ci-passed.sh`). It looks for the commit's candidate that passed; with none the tag's run builds
   the files itself, which takes over an hour more (`-f rebuild=true` by hand on the tag does so whatever there is).
   - **promote**: the candidate's files become this run's, where `.github/scripts/candidate.sh` finds that the run is this workflow's on this
     very commit and passed, that every job of it but the GPU machine's install check ran on GitHub's machines, and that the build
     provenance GitHub signed for that run names exactly these files with these sha256. Otherwise the release stops there.
2. **build** (the candidate; not in the tag's run after it): the GPU kernels, one job for each generation of GPU, compiled once for every system; then the compression program, its libraries and the PyPI wheels (Linux x86_64 and aarch64 at glibc 2.28, macOS arm64), the
   engine (Linux x86_64 and aarch64, CUDA 13 and 12 kernels; the program with every package of kernels and the core one side by side), the Mac's
   program with the engine beside its compression program, and the Windows x86_64 zip; each checked where it was built, the zip
   installed, and the wheels by `cargo xtask wheel-check` (what PyPI takes, RECORD's digests, the program against the wheel's tag), with
   no Python.
3. **sign**, in both runs: provenance, an SBOM and Sigstore signatures; the compression program's by `release.yml`, the engine's by `release-gpu.yml`
   (a piece of the same run, kept under the name every released verifier checks; docs/verify-releases.md). The tag's run signs at the tag,
   which is what the installers and `glyd update` ask for.
4. **release**: the 76 files checked (names, sha256, signatures as the installers check them) and attached to the release page, which
   is published once every file is there.
5. **pypi**, **docker**: `glyd` to PyPI by trusted publishing; the images built from the release's own files, run, pushed and tagged.
6. **release-files**: `Formula/glyd.rb` and the winget manifests regenerated from the release's files, as the run's artifact.
7. **install**: the release installed as users install it (pip install and uninstall with Python 3.8 and 3.14, install.sh on Linux
   x86_64, aarch64 and macOS, and a first answer on the GPU machine). The only Python a release runs is the PyPI channel's own: pip here,
   and PyPA's publishing action in **pypi**.
8. **site**: `gh workflow run ci.yml --ref main -f task=site`, which publishes the tag's guide at `/guide/vX.Y.Z/`.

It runs on GitHub's machines only: its files are signed and published, and the project's own machines keep state between jobs and run
pull requests' code. The candidate takes about as long as CI's full run beside it; the engine's builds are the long part of it.

**Rehearsal**: `gh workflow run release.yml --ref BRANCH` runs every build, check and signature of BRANCH under a throwaway pre-release
version that exists only in that run (`-f version=X.Y.ZrcN`; default the next patch's rcN, N the run's number), and each publishing job
as a dry run that checks its inputs and prints what it would do. It publishes nothing: no tag, release, PyPI upload, image, tap commit,
pull request or site deploy. `-f task=rocm` builds `glyd` for AMD GPUs and its image alone, which no release has yet. What it cannot try: PyPI's trusted publishing, the release page, the push to ghcr.io, the tap and the site
deploy.

## Two releases side by side

A rolling upgrade (the Helm chart's, or any load balancer's) has replicas of the release before and of the new one answering the same clients for a
while. The rule of what may serve side by side:

- **Behind one gateway or Service**: two releases with the same HTTP contract, the `api` that `/version` and `/v1/glyd/info` say (`glyd-serve/1`).
  Within one contract a request either release takes, both answer in the same shape: a later release adds, it does not take away or change a
  field's kind; what `/v1/glyd/info` gained is counted by its `info_version` and a client reads the keys it knows. A release that changes `api` is
  not rolled beside the one before it: its replicas take over at once (a second release and a switch of the Service), and its notes say so.
- **Metrics**: every family `/metrics` of the release before exports, the new one exports, by the same name and kind; a family may be added. During
  a roll a dashboard, an alert or an autoscaler built on the new release reads the older replicas without the families they lack.
- **The cache's events** (`/v1/glyd/kv/events`): the same tokens name the same blocks in both (`kv::block_hash`); a change of the naming is a
  change of `api`, so a router reading both never takes one block for another.
- **Packs and the cache volume**: a release reads every pack format the releases before it wrote (`packcheck`, and the codec's formats in
  `tests/format_compat.rs`); the release before need not read a format the new one writes. Replicas of two releases that share one cache volume
  (ReadWriteMany) are safe where the new release's notes name no new pack format; otherwise give the new release its own volume for the roll.
- **One `glyd cluster` or Starlings group, and range workers**: one release across the group. `glyd cluster up` and `join` carry each machine's
  release in the join code and the approval code, and refuse two releases at the start, naming both (a machine on a release before this check
  is refused as such). The cluster's lower-level commands (`invite`, `join` with an invitation file, `approve`) do not check it: upgrade a group
  whole. A range worker is its own machine's engine, so it is that machine's release.

Each release's full CI run (the one `release_ready.sh` requires on its commit) serves the latest published release beside the commit's engine on a
small random model on the CPU, one after the other, and fails on a broken rule (`scripts/release_skew_check.sh OLDER NEWER`): `api` the same, every
metric family of the older in the newer, every field of the older's `/v1/glyd/info` to its second level in the newer with the same kind, and the
same completion, chat and streamed requests answered 200 by both with the older's keys.

## Before the release

- [ ] Numbers in the notes match their records (benchmarks/, research/*/results/: no number without a results file).
- [ ] Every family or level the notes name as new runs from its publisher's own release as downloaded, on a GPU: `glyd fit`, `glyd prepare`
      and `glyd serve` of the release itself, no edited file.
- [ ] Plain style everywhere (first person, raw numbers, no adjectives, no comparisons with other projects).
- [ ] The release notes, `notes.md` (the template below).

## Release day

1. The version: `cargo xtask bump-version X.Y.Z` (the four Cargo.toml and their Cargo.lock entries, both installers' pins, the Helm chart's `appVersion`, CHANGELOG's
   heading with the `changelog.d/` entries under it). Pull request to main, CI green, merged.
   (A release from its own branch, `release-X.Y.Z`: the same commit there.)
2. `scripts/release.sh candidate X.Y.Z main` (or no branch for `release-X.Y.Z`): the candidate and CI's full run on the branch's head, side by
   side. No later push stops either; a new commit needs both again.
3. When both have passed: `scripts/release.sh tag X.Y.Z notes.md <the commit>` (`scripts/release_ready.sh X.Y.Z <the commit>` must say READY and
   the commit must have its candidate; it tags `vX.Y.Z` there, pushes the tag, and makes the release page a draft with `notes.md` as its notes). The tag starts the pipeline;
   `gh run watch` follows it. A draft made by hand keeps its notes; without one, the pipeline makes it with the CHANGELOG's section.
4. When the run's `release-files` job has passed: `scripts/release.sh files X.Y.Z` opens the pull request of `Formula/glyd.rb` and
   `winget/manifests/g/Glyd/Glyd/X.Y.Z/` (from the run's artifact, signed off by you, auto-merge on), and `scripts/release.sh tap X.Y.Z`
   puts the formula in the tap (the tap's clone is given this clone's `user.name` and `user.email`). Then
   `scripts/release.sh check X.Y.Z`: the install check by hand, Homebrew included (`gh workflow run release.yml --ref main -f task=install-check
   -f tag=vX.Y.Z`), its run asked after every 3 minutes until it ends.
5. winget: once the files' pull request has merged, a pull request to microsoft/winget-pkgs that adds that folder as it is
   (`wingetcreate submit winget/manifests/g/Glyd/Glyd/X.Y.Z`, or a fork and a pull request by hand).
6. getglyd.com: a pull request to the site's repository, which the owner approves (its own RELEASING.md has the steps): the tag's
   `scripts/install.sh` and `scripts/install.ps1` copied into its `public/` byte for byte, the release data and the post set to X.Y.Z.
   The site's deploy puts them at its root (content type `text/plain`, `Cache-Control: no-cache`). Not a copy into the bucket by hand: each
   deploy writes what the repository holds over the bucket and removes an installer it does not hold, so a hand copy lasts until the next one.
   Once the pull request has merged and deployed: `curl -fsSL https://getglyd.com/install.sh | cmp - <(git show vX.Y.Z:scripts/install.sh)`,
   and the same for `install.ps1`.
7. Post (r/LocalLLaMA etc.) only after 1-6 are live and a clean install works.

The consumer benchmarks are by hand, never part of a release: `gh workflow run release.yml --ref main -f task=consumer-bench`.

When the tag's own run cannot be fixed by re-running a job (its workflow is wrong), the fix is a new patch release: a release's files are
signed by the workflow at its tag, which is what the installers check. In an emergency only, a release without CI's full run on its
commit: `gh workflow run release.yml --ref vX.Y.Z -f untested_ok=true`.

## Release notes template

```
Glyd X.Y.Z

- <Model family>: `glyd run <ORG/NAME>[:<level>]` runs the publisher's own release (<size> GB downloaded; a lossy level is packed on
  your machine once, <minutes> on <card>). Measured, one user:
  - <card>: <plain> tokens a second, <with drafting> with the draft model (same output); <prompt> tokens read in <s> s.
  - <what the output was held to: a reference engine, the layer check, or nothing yet>.
- <Feature>: <what it does for the user, one or two lines>.
- <Fix>: <what was wrong, what happens now>.

Known limits
- <flat statements>

Install: curl -LsSf https://getglyd.com/install.sh | sh (the glyd program alone: pip install glyd==X.Y.Z, or brew upgrade glyd)
```
