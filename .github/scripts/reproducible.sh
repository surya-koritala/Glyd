#!/usr/bin/env bash
# Two builds of a released program from this source give the same bytes (#259): the program is built twice, each from a copy of the tree of its own
# and into a target folder of its own (nothing shared but the toolchain and the crates' sources), and the two files are compared.
#   reproducible.sh PACKAGE BIN [DIR]    PACKAGE and BIN as cargo names them (glyd glyd; glyd-engine glyd-engine); DIR: the crate's folder where it is
#                                         a workspace of its own (glyd-engine). Exits 1, naming both digests, where the two differ.
set -euo pipefail
pkg=$1; bin=$2; dir=${3:-.}
# SAME_FOLDER=1: the two copies of the tree take turns at one path (the engine's tests read fixtures by the path of its source, which the program
# holds; a release's builds all run at one path, so this is the comparison that says whether a release's build repeats)
same=${SAME_FOLDER:-}
work=$(mktemp -d "${RUNNER_TEMP:-/tmp}/repro.XXXXXX")
root=$(git rev-parse --show-toplevel)
for n in a b; do
  # (the tree as committed, in a folder of another name: a path that reached the binary would make the two differ)
  src="$work/src-$n"; [ -n "$same" ] && src="$work/src"
  git -C "$root" worktree add --detach -q "$src" HEAD
  (cd "$src/$dir" && CARGO_TARGET_DIR="$work/target-$n" CARGO_INCREMENTAL=0 cargo build --release --locked -p "$pkg" --bin "$bin")
  git -C "$root" worktree remove --force "$src"
done
sum() { sha256sum "$work/target-$1/release/$bin" | cut -d' ' -f1; }
a=$(sum a); b=$(sum b)
if [ "$a" != "$b" ]; then
  echo "::error::two builds of $bin differ: $a and $b"
  exit 1
fi
echo "two builds of $bin are the same bytes: sha256 $a"
