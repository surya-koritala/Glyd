#!/bin/sh
# The user guide, built: the models page from the code, the tools page's tables from their runs, the day-0 page's table from the branch day0, then mdBook, then the fit calculator's planner and data (scripts/build_fitcalc.sh).
#   scripts/build_site.sh OUT_DIR        (needs cargo and mdbook 0.4.x on the PATH; the calculator, the wasm32-unknown-unknown target)
# CI (.github/workflows/ci.yml, job site, also by hand: -f task=site, which a release's run starts) runs this for main and for each release tag.
set -eu
[ $# -eq 1 ] || { echo "usage: scripts/build_site.sh OUT_DIR" >&2; exit 2; }
cd "$(dirname "$0")/.."
out=$(mkdir -p "$1" && cd "$1" && pwd)
cargo xtask gate-docs
cargo xtask gen-models
cargo xtask gen-reference
cargo xtask tool-tables
# the day-0 page's table (docs/guide/src/day-0.md): the record the nightly check of new releases keeps on the branch day0 (xtask/src/day0.rs), as it is
# now; a build that cannot fetch it says so on the page
rec=$(mktemp)
if git fetch -q https://github.com/surya-koritala/Glyd.git day0 2> /dev/null && git show FETCH_HEAD:day0.tsv > "$rec" 2> /dev/null; then
  cargo xtask day0 page "$rec" docs/guide/src/day0-table.md
else
  cargo xtask day0 page - docs/guide/src/day0-table.md
fi
rm -f "$rec"
mdbook build docs/guide -d "$out"
scripts/build_fitcalc.sh "$out/fit"
