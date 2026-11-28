# Releasing Glyd

One version number, `X.Y.Z`, for everything a release ships. No other numbering anywhere: no per-model repos with their own
versions, no separate model versions.

| Where | What carries X.Y.Z |
|---|---|
| GitHub, surya-koritala/Glyd | tag `vX.Y.Z` and a release page (notes below, binaries attached) |
| PyPI | `glyd` X.Y.Z (a wheel of the glyd program for each platform; no `glyd-gpu` from v0.36.0) |
| Homebrew | surya-koritala/homebrew-glyd formula X.Y.Z |
| Hugging Face | every `glyd/*` model repo added or changed in this release gets tag `vX.Y.Z` (the Glyd that packed it); its card says "Glyd X.Y.Z or newer" |
| Site | version badge, the models table, install.sh from the tag byte for byte |

New models ship through `glyd run` only (`glyd run glyd/gemma-4-31B-wren`). Model repos are `glyd/<model>-<level>`, the level a
bird: penguin, kestrel, linnet, wren, hummingbird.

## Before the release

- [ ] Every model in the release is on the Hub (private until release day), with a complete card (research/*/CARD-*.md, the HF card
      template) and passes `glyd verify`.
- [ ] Each model card's first screen: what the quant is (bits per weight, lossless or not, against what), quality against the
      original (KLD + one non-saturated eval), speed on 2-3 common cards with the machine named, known limits, how-it-works link.
- [ ] Numbers in the notes and cards match research/*/results/ (no number without a results file).
- [ ] Every lossy pack in the release has a quality card that says publish (`quality.json` in the pack; docs/quality.md); `ship` will not upload one without it.
- [ ] Consumer benchmarks: `scripts/consumer_bench.sh` on each owned GPU's tier (or the `Consumer bench` workflow), the results and page in
      `benchmarks/consumer/vX.Y.Z/`; the 1x H100 occupancy check held to the last one (benchmarks/consumer/README.md).
- [ ] Binaries: the tag's workflows build Linux in the manylinux_2_28 image (glibc 2.28) and write each sha256 (step 3).
- [ ] Clean-install check on a fresh machine: `curl -LsSf https://raw.githubusercontent.com/surya-koritala/Glyd/vX.Y.Z/scripts/install.sh | sh` on Linux with an NVIDIA GPU,
      then `glyd run` each new model and `glyd verify` it; and the binary wheel: `pip install glyd==X.Y.Z` in a fresh virtual environment, its `glyd --version`
      says X.Y.Z, a file goes through `glyd --max` and `glyd -d` and back, and its `glyd run` says how to get the engine.
- [ ] Plain style everywhere (first person, raw numbers, no adjectives, no comparisons with other projects).

## Release day (one repository: surya-koritala/Glyd)

1. `cargo xtask bump-version X.Y.Z` (the four Cargo.toml and their Cargo.lock entries, both installers' pins), CHANGELOG `## Unreleased` → `## vX.Y.Z`,
   with every `changelog.d/*.md` entry put under it and the files removed.
   PR to main, CI green.
2. `scripts/release_ready.sh X.Y.Z` on the merge commit, then tag `vX.Y.Z` there, push the tag, and right away
   `gh release create vX.Y.Z --verify-tag --notes-file notes.md` (notes below): both workflows upload to that release.
3. The tag runs both release workflows from this source:
   - `release.yml`: the `glyd` CLI tarballs and the wheels of the glyd program (`cargo xtask wheel`) attached to the release, `glyd` to PyPI and crates.io.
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
6. Hugging Face: flip the release's model repos to public, tag each `vX.Y.Z`.
7. Homebrew formula PR + tap commit.
8. Site PR (owner approves).
9. Post (r/LocalLLaMA etc.) only after 1-8 are live and a clean install works.

## Release notes template

```
Glyd X.Y.Z

- <Model family> at `:<level>`: `glyd run <command>` downloads `glyd/<repo>` (<size> GB). <One line: what the level is, e.g.
  "Google's QAT weights kept bit for bit, 4.5 bits per weight">. Measured, one user:
  - <card>: <plain> tokens a second, <with drafting> with the draft model (same output); <prompt> tokens read in <s> s.
  - <eval> <score> (<n> questions), KLD <x> against <reference>.
- <Feature>: <what it does for the user, one or two lines>.
- <Fix>: <what was wrong, what happens now>.

Known limits
- <flat statements>

Install: curl -LsSf https://getglyd.com/install.sh | sh (the glyd program alone: pip install glyd==X.Y.Z, or brew upgrade glyd)
```
