# Releasing Glyd

One version number, `X.Y.Z`, for everything a release ships. No other numbering anywhere: no per-model repos with their own
versions, no separate model versions.

| Where | What carries X.Y.Z |
|---|---|
| GitHub, surya-koritala/Glyd | tag `vX.Y.Z` and a release page (notes below, binaries attached) |
| PyPI | `glyd` X.Y.Z (a wheel of the glyd program for each platform) |
| Homebrew | surya-koritala/homebrew-glyd formula X.Y.Z |
| GitHub Container Registry | `ghcr.io/surya-koritala/glyd:X.Y.Z` (the engine) and `:X.Y.Z-cpu`, amd64 and arm64 (`.github/workflows/docker.yml`, after the engine's release workflow) |
| winget | `Glyd.Glyd` X.Y.Z, a pull request to microsoft/winget-pkgs (step 7) |
| Hugging Face | nothing, as a rule: a release makes no `glyd/*` model repository (below). Only where a release deliberately includes a packed model: that repo gets tag `vX.Y.Z` (the Glyd that packed it) and its card says "Glyd X.Y.Z or newer" |
| Site | version badge, the models table, install.sh from the tag byte for byte |

No model repository is made as a routine part of a release (the owner's decision, 2026-12-04). The engine reads a model's own release
from its publisher (`glyd run ORG/NAME`) and packs a lossy level on the user's machine, once, so a new family or level needs nothing
on the Hub. The `glyd/*` repositories that exist stay up and keep working. A very large model may still be packed ahead for users,
case by case, when the owner says so; its repo is `glyd/<model>-<level>`, the level a bird: penguin, kestrel, linnet, wren,
hummingbird. The steps marked "packed model" below are for such a release only.

## Before the release

- [ ] Numbers in the notes match their records (benchmarks/, research/*/results/: no number without a results file).
- [ ] Every family or level the notes name as new runs from its publisher's own release as downloaded, on a GPU: `glyd fit`, `glyd prepare`
      and `glyd serve` of the release itself, no edited file (a release whose config differs from the small test models' has been missed
      this way).
- [ ] Packed model, only where this release deliberately includes one: it is on the Hub (private until release day) with a complete
      card (research/*/CARD-*.md, the HF card template; its first screen: what the quant is, quality against the original, speed on 2-3
      common cards with the machine named, known limits) and passes `glyd verify`; a lossy pack has a quality card that says publish
      (`quality.json` in the pack; docs/quality.md): `ship` will not upload one without it.
- [ ] Consumer benchmarks: `scripts/consumer_bench.sh` on each owned GPU's tier (or the `Consumer bench` workflow), the results and page in
      `benchmarks/consumer/vX.Y.Z/`; the 1x H100 occupancy check held to the last one (benchmarks/consumer/README.md).
- [ ] Binaries: the tag's workflows build Linux in the manylinux_2_28 image (glibc 2.28) and write each sha256 (step 3).
- [ ] Clean-install check on a fresh machine: `curl -LsSf https://raw.githubusercontent.com/surya-koritala/Glyd/vX.Y.Z/scripts/install.sh | sh` on Linux with an NVIDIA GPU,
      then `glyd run` a model of each family the notes name as new (and `glyd verify` a packed model, where the release has one); and the binary wheel: `pip install glyd==X.Y.Z` in a fresh virtual environment, its `glyd --version`
      says X.Y.Z, a file goes through `glyd --max` and `glyd -d` and back, and its `glyd run` says how to get the engine.
- [ ] Plain style everywhere (first person, raw numbers, no adjectives, no comparisons with other projects).

## Release day (one repository: surya-koritala/Glyd)

1. `cargo xtask bump-version X.Y.Z` (the four Cargo.toml and their Cargo.lock entries, both installers' pins), CHANGELOG's heading for the
   release (`## Unreleased` or `## vX.Y.Z (Unreleased)` becomes `## vX.Y.Z` with the date; where the changelog has neither, as a release
   leaves it, the heading is put before the last release's), with every `changelog.d/*.md` entry put under it and the files removed.
   PR to main, CI green.
   Right after it merges, start CI's full run on the merge commit by hand, which no later push stops: `gh workflow run ci.yml --ref main -f commit=<the merge commit>`.
2. `scripts/release_ready.sh X.Y.Z` on the merge commit, then tag `vX.Y.Z` there, push the tag, and right away
   `gh release create vX.Y.Z --verify-tag --notes-file notes.md` (notes below): both workflows upload to that release.
3. The tag runs both release workflows from this source:
   - `release.yml`: the `glyd` CLI tarballs and the wheels of the glyd program (`cargo xtask wheel`) attached to the release, and `glyd` to PyPI. Its crates.io step is skipped unless the
     `CARGO_REGISTRY_TOKEN` secret is set; none is, and nothing has been published to crates.io.
   - `release-gpu.yml`: the engine, and the engine bundles
     (`glyd-engine-vX.Y.Z-linux-*.tar.gz` and their `.sha256`: `glyd` with the engine linked, `glyd-engine` as a link to it, LICENSE; the engine loads
     no GPU library, so none is in them; and, where its job succeeded, `glyd-engine-vX.Y.Z-windows-x86_64.zip` with its `.sha256`) attached to the same
     GitHub release (`attach-engine`), which `install.sh` and `ibis/tools/install.sh` download.
4. Check the release page has the CLI tarballs, the wheels and the engine bundles (the Linux tarballs, and the Windows zip where its job succeeded), each tarball's `.sigstore.json`, `SHA256SUMS`, `SHA256SUMS-engine` and the two SBOMs
   (`*.spdx.json`), and verify one tarball as a user would (docs/verify-releases.md).
   Then run the site's workflow by hand on main, so that the guide of this tag is published at `/guide/vX.Y.Z/`:
   `gh workflow run pages.yml --ref main` (the release's own run builds the site and does not deploy it: a tag may not deploy to Pages).
5. getglyd.com: the owner puts the tag's `scripts/install.sh` and `scripts/install.ps1` at the site's root (content type
   `text/plain`, `Cache-Control: no-cache`) and invalidates `/install.sh` and `/install.ps1` in its CDN; the site does not follow
   the repository, so `curl -LsSf https://getglyd.com/install.sh | sh` installs the last version uploaded. Then check both:
   `curl -fsSL https://getglyd.com/install.sh | cmp - <(git show vX.Y.Z:scripts/install.sh)`, and the same for `install.ps1`.
6. Hugging Face: nothing, unless this release deliberately includes a packed model; then flip that repo to public and tag it `vX.Y.Z`.
7. Homebrew formula PR + tap commit. winget: `sh scripts/winget_manifest.sh X.Y.Z` writes `winget/manifests/g/Glyd/Glyd/X.Y.Z/` from the release's
   `SHA256SUMS-engine` (its signature checked where cosign is on the PATH); commit it here, then the owner opens a pull request to microsoft/winget-pkgs
   that adds that folder as it is (`wingetcreate submit winget/manifests/g/Glyd/Glyd/X.Y.Z`, or a fork and a PR by hand). `winget.yml` regenerates the manifests of the
   release when it is published and weekly (and of the version in Cargo.toml on a pull request that touches `winget/`), runs `scripts/check_winget.sh` on them, and fails where the folder committed here is not the regenerated one. The Docker images need
   nothing: `docker.yml` builds and pushes them when the engine's release workflow finishes; check `docker run --rm ghcr.io/surya-koritala/glyd:X.Y.Z --version`.
8. Site PR (owner approves).
9. Post (r/LocalLLaMA etc.) only after 1-8 are live and a clean install works.

## Release notes template

```
Glyd X.Y.Z

- <Model family>: `glyd run <ORG/NAME>[:<level>]` runs the publisher's own release (<size> GB downloaded; a lossy level is packed on
  your machine once, <minutes> on <card>). Measured, one user:
  - <card>: <plain> tokens a second, <with drafting> with the draft model (same output); <prompt> tokens read in <s> s.
  - <what the output was held to: a reference engine, the layer check, or nothing yet>.
- (only where the release includes a packed model) <Model> at `:<level>`: `glyd run glyd/<repo>` downloads it packed (<size> GB);
  <eval> <score> (<n> questions), KLD <x> against <reference>.
- <Feature>: <what it does for the user, one or two lines>.
- <Fix>: <what was wrong, what happens now>.

Known limits
- <flat statements>

Install: curl -LsSf https://getglyd.com/install.sh | sh (the glyd program alone: pip install glyd==X.Y.Z, or brew upgrade glyd)
```
