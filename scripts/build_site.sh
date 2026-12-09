#!/bin/sh
# The user guide, built: the models page from the code, then mdBook, then the fit calculator's planner and data (scripts/build_fitcalc.sh).
#   scripts/build_site.sh OUT_DIR        (needs cargo and mdbook 0.4.x on the PATH; the calculator, the wasm32-unknown-unknown target)
# CI (.github/workflows/ci.yml, job site, also by hand: -f task=site, which a release's run starts) runs this for main and for each release tag.
set -eu
[ $# -eq 1 ] || { echo "usage: scripts/build_site.sh OUT_DIR" >&2; exit 2; }
cd "$(dirname "$0")/.."
out=$(mkdir -p "$1" && cd "$1" && pwd)
cargo xtask gate-docs
cargo xtask gen-models
cargo xtask gen-reference
mdbook build docs/guide -d "$out"
scripts/build_fitcalc.sh "$out/fit"
