# Verifying a release

Every release's files are signed and attested by the release's own run, with no key of ours involved: GitHub's OIDC identity for the workflow run is
what Sigstore certifies. One run of `.github/workflows/release.yml` builds and signs a release; the compression program's files are signed by `release.yml`
itself, and the engine's by `release-gpu.yml`, a piece of the same run (a certificate names the workflow file whose job signed, and that is the name every
earlier release's engine files carry). A file that did not come from `surya-koritala/Glyd`'s release run at a `v*` tag does not verify.

## What is published

For a release `vX.Y.Z`, on its GitHub release page:

| File | What it is |
|---|---|
| `glyd-vX.Y.Z-PLATFORM.tar.gz`, `glyd-engine-vX.Y.Z-PLATFORM.tar.gz`, the wheels | the files themselves (`.sha256` beside each tarball, as before) |
| `glyd-core-vX.Y.Z-PLATFORM.tar.gz` | the engine with no GPU kernels in it, which the installers and `glyd update` take (from 0.42.0) |
| `glyd-backend-vX.Y.Z-PLATFORM-PACKAGE.tar.gz` | [a package of GPU kernels](backends.md), which that program fetches for the computer's GPU |
| `glyd-hip-runtime-vX.Y.Z-PLATFORM.tar.gz` | [AMD's runtime](backends.md#amds-runtime), in releases with kernels for AMD GPUs, for a computer that has none; the sources of its LGPL parts in `...-sources.tar.gz` |
| `glyd-code-vX.Y.Z-PLATFORM.tar.gz` (`.zip` for Windows) | [Glyd Code](guide/src/tools.md#a-coding-agent-glyd-code), the coding agent that `glyd code` downloads once you say yes (after v0.43.0) |
| `glyd-code-vX.Y.Z-sources.tar.gz` | the sources of the parts of Glyd Code that are under the LGPL |
| `SHA256SUMS` and `SHA256SUMS-engine` | the SHA-256 of the compression program's tarballs and wheels and of Glyd Code's files, and of the engine's tarballs, Windows zips and packages of kernels |
| `FILE.sigstore.json` | a keyless [cosign](https://docs.sigstore.dev/) signature bundle for each tarball and for each `SHA256SUMS*` list |
| `glyd-vX.Y.Z.cdx.json`, `glyd-engine-vX.Y.Z.cdx.json` | the same SBOM as CycloneDX JSON, for tools that read that form |
| `glyd-vX.Y.Z.spdx.json`, `glyd-engine-vX.Y.Z.spdx.json` | an SBOM (SPDX 2.3) of the source the files were built from (the Rust crates in `Cargo.lock`) |

Each tarball, zip, wheel and package of kernels holds `LICENSE` and `NOTICE`, the credits of the work of others that is in it (the releases up to v0.43.0 hold `LICENSE` alone).

Also, for every file listed in the `SHA256SUMS*`: a GitHub [build provenance attestation](https://docs.github.com/actions/security-guides/using-artifact-attestations-to-establish-provenance-for-builds)
and an SBOM attestation, stored by GitHub. The wheels on PyPI carry PyPI's own attestations (trusted publishing), shown on each file's page there.

## Check a file

With the [GitHub CLI](https://cli.github.com/) (the simplest). Always name the workflow and the tag: an attestation by itself only says that some workflow of this repository, on some branch or pull request, attested a file with that digest.

```
gh attestation verify glyd-vX.Y.Z-linux-x86_64.tar.gz --repo surya-koritala/Glyd \
  --signer-workflow surya-koritala/Glyd/.github/workflows/release.yml --source-ref refs/tags/vX.Y.Z
gh attestation verify glyd-vX.Y.Z-linux-x86_64.tar.gz --repo surya-koritala/Glyd \
  --signer-workflow surya-koritala/Glyd/.github/workflows/release.yml --source-ref refs/tags/vX.Y.Z --predicate-type https://spdx.dev/Document/v2.3
```

The first checks that the release's run at the tag signed for the file (the workflow, the tag, the commit); the second, its SBOM. For the engine's files (`glyd-engine-...`) the signing workflow is `release-gpu.yml`.

From the first release made in two runs on (after v0.44.1), the files are built and tried before the tag, by a run of the same workflow on the same commit (the
candidate), and the tag's run publishes them once it has checked that run's own provenance for each of them. That provenance stays, and says which run built a file: the same
command with the branch in place of the tag, `--source-ref refs/heads/release-X.Y.Z` (or `refs/heads/main`), and the tag's commit, `--source-digest COMMIT`.

With `cosign` alone, no GitHub account needed:

```
cosign verify-blob --bundle glyd-vX.Y.Z-linux-x86_64.tar.gz.sigstore.json \
  --certificate-identity https://github.com/surya-koritala/Glyd/.github/workflows/release.yml@refs/tags/vX.Y.Z \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  glyd-vX.Y.Z-linux-x86_64.tar.gz
```

The identity is exact: the workflow (`release.yml`; `release-gpu.yml` for the engine's files) at the tag of the release you are checking.

Or verify the list once and check the files against it: `cosign verify-blob` the same way on `SHA256SUMS` (and `SHA256SUMS-engine`), then `sha256sum -c SHA256SUMS --ignore-missing`.

A file that was changed, or built by anything else, fails both: CI (`.github/workflows/ci.yml`, job `sign`) runs these commands on a test file, including a changed one that must fail.

A package of GPU kernels has no `.sigstore.json` of its own: the signed `SHA256SUMS-engine` names it, and so does the program. The SHA-256 of
each of its packages, and of AMD's runtime, is written into the program when both are built, and it refuses a file that differs. Checking the program's signature
checks its packages with it, on a computer with no network too.

## install.sh checks it for you

From release 0.34.0, `scripts/install.sh` downloads the signature beside each tarball it installs (the compression program's and the engine's) and checks it with cosign
(yours if there is one on PATH, else cosign v3.1.4, downloaded and checked against its sha256) against the release workflow that built it, at that release's tag. A tarball that is unsigned, altered
or signed by anything else is not installed. A release before 0.34.0 has no signature: the installer says so and goes on with the sha256 alone.

- `GLYD_SKIP_VERIFY=1` installs a tarball without the signature check (the sha256 is still checked), for a mirror or a build of your own that has none.
- `GLYD_VERIFY_REF` (`refs/heads/BRANCH`) replaces the release's tag in that identity, to try the files of a rehearsal of the release from a branch (`gh workflow run release.yml --ref BRANCH`); `GLYD_VERIFY_IDENTITY` replaces the whole identity.
- `GLYD_ENGINE_TARBALL` (your own build of the engine) is not checked: it is yours.

`scripts/check_install_verify.sh` (run in CI) checks these cases with a stand-in cosign. The release's run checks every file's signature as the installers do before it attaches it, and runs the installer on the published release.

## The provenance level, and builds that repeat

The build provenance of a release's files meets **SLSA Build Level 2**: the files are built and attested on GitHub's hosted runners by this
repository's `release.yml` on the release's commit (in the tag's run, or in its candidate's, whose attestations the tag's run verifies before it signs at the tag), and the attestation is signed by GitHub's service, not by anything the build's own steps hold. It is
not Level 3: the jobs that build are jobs of the same workflow as the ones that sign, not an isolated builder. The level is checked, not only
stated: every release's run verifies each file's attestation against the workflow and the tag before it attaches the file (the `gh attestation
verify` lines above are the same check), and CI does so for a test file on every change to the signing steps.

Builds repeat: two builds of `glyd` from one commit with the pinned toolchain give the same bytes. CI builds it twice, each from a copy of the tree
in a folder of its own and into a target folder of its own, and fails where the two differ (`.github/scripts/reproducible.sh`). To check a
release's `glyd` yourself, build the tag with the toolchain `rust-toolchain.toml` names (`cargo build --release --locked -p glyd --bin glyd`, on
the platform of the file) and compare the binary inside the tarball. The engine's program repeats the same way (no folder it was built in is written into it: its
development commands find the source tree when they run): CI builds it twice, in two folders, each night. That comparison is of the Rust
program; the GPU kernels inside a release's tarball are built by NVIDIA's compiler in the release's run and are not rebuilt by it.

## What is not covered yet

- Platform code signing (Windows Authenticode, Apple notarization) needs certificates that only the owner can get: [#223](https://github.com/surya-koritala/Glyd/issues/223). Until then Windows SmartScreen and macOS Gatekeeper warn about the downloaded programs (`glyd.exe`: More info, Run anyway; `glyd` on a Mac: `xattr -d com.apple.quarantine glyd`); the attestations and signatures above are how to check that a file is the release's.
- The later backend downloaders (P7b) and `glyd update` (P21) will use the same check.
