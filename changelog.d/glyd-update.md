- `glyd update` moves an install made by `install.sh` or `install.ps1` to the latest release, or to the one named (`glyd update 0.36.1`, to go back):
  the release's files for this computer, each checked against the release's `SHA256SUMS` and its Sigstore signature (cosign, as `install.sh` checks
  it), laid out beside the install, started once, and put in place in one step. `--check` says what is installed and what is newest and changes
  nothing. A `glyd` that Homebrew, pip, uv or cargo installed is not replaced: the command that updates it is said. Offline it refuses in words;
  models and the config file are not touched.
