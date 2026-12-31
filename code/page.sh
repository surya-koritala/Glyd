#!/bin/bash
# The page of Glyd Code, which glyd code --web opens: OpenCode's own (packages/desktop/apps/web, Rust made into WebAssembly) with this folder's patches.
#
#   code/page.sh key      the sum of all that the page is made of
#   code/page.sh          builds it, and packs it as target/glyd-code/page-KEY.tar.gz, which build.sh puts into the program
#   code/page.sh of FILE  the sum of what is in the packed page FILE: of the sorted list of its files, each with its own sum and its path. (Of the archive itself it would be one
#                         of the tar and the gzip that wrote it: their versions write the same files with other bytes around them)
#   code/page.sh sum FILE holds FILE to the sum that page.sum has for this key
#
# Building it takes far longer than all the rest, so it is built once for each key and kept (.github/workflows/release.yml); build.sh does not build it.
# Two builds of one key have the same files, byte for byte: each is made in the same folder (paths stand in the finished files) and with the time of OpenCode's commit, whoever builds.
# Needs what build.sh needs, and rustup, PowerShell (pwsh) and about 20 GB of disk; Linux x86_64. The page is the same for every system.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/pin"
work=${GLYD_CODE_WORK:-$(dirname "$here")/target/glyd-code}

sha() { if command -v sha256sum > /dev/null; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1; }
of() (
  at=$(mktemp -d) || exit 1
  trap 'cd / && chmod -R u+rwX "$at" && rm -rf "$at"' EXIT
  tar -xzf "$1" -C "$at" || exit 1
  cd "$at" || exit 1
  # (a link, or a name that would be two lines of the list, is none of the page's)
  odd=$(find . ! -type d \( ! -type f -o -name '*[[:cntrl:]]*' \) | head -1)
  [ -z "$odd" ] || { echo "glyd code: $1 has in it what is no plain file: $odd" >&2; exit 1; }
  find . -type f | LC_ALL=C sort | while IFS= read -r f; do printf '%s  %s\n' "$(sha < "$f")" "${f#./}"; done | sha
)
if [ "${1:-}" = of ]; then of "$2"; exit; fi

# (each file by its name and its sum, in one order everywhere: OpenCode's commit, what changes the page's part of it, and how it is built)
key() {
  (
    cd "$here"
    { printf '%s\n' pin source.sh page.sh page-names.ts page-licences.ts licences/oxc.txt licences/ghostty.txt; grep -l '^+++ b/packages/desktop/' patches/*.patch; find files/packages/desktop page-icons -type f; } |
      LC_ALL=C sort | while read -r f; do echo "$(sha < "$f")  $f"; done
  ) | sha | cut -c1-16
}
if [ "${1:-}" = key ]; then key; exit 0; fi
if [ "${1:-}" = sum ]; then
  got=$(of "$2")
  want=$(sed -n "s/^$(key) //p" "$here/page.sum")
  [ "$got" = "$want" ] && { echo "glyd code: the page of $(key), as page.sum has it"; exit 0; }
  echo "glyd code: the page $2 of the key $(key) has the sum $got, and page.sum has ${want:-none for that key}" >&2
  exit 1
fi

# (every account can write beside it: it is made here, for this account alone, and taken away at the end)
fixed=/var/tmp/glyd-code-page
mkdir -m 700 "$fixed" 2> /dev/null || {
  echo "glyd code: $fixed is there already, and the page is built in a folder of its own making. If it is yours, from a build that was cut off, remove it." >&2
  exit 1
}
trap 'cd / && chmod -R u+rwX "$fixed" && rm -rf "$fixed"' EXIT
source_at=$fixed/source
export CARGO_HOME=$fixed/cargo CARGO_TARGET_DIR=$fixed/target
PATH=$CARGO_HOME/bin:$PATH
. "$here/source.sh"
desktop=$src/packages/desktop
cp "$here"/page-icons/*.png "$desktop/apps/web/pwa/icons/"
"$bun" "$here/page-names.ts" "$src"

# (their script reads the commit it is built from, and puts it into the page: with the time that OpenCode's own has, as their files have it)
time=$(date -r "$src/LICENSE" +%s)
export GIT_AUTHOR_DATE="@$time +0000" GIT_COMMITTER_DATE="@$time +0000"
git -C "$src" init -q
git -C "$src" -c user.name=page -c user.email=page@localhost commit -q --allow-empty -m "OpenCode $TAG with Glyd's patches"
cd "$desktop"
rustup toolchain install --profile minimal --no-self-update
rustup target add wasm32-unknown-unknown
wants=$(grep -A1 '^name = "wasm-bindgen"$' Cargo.lock | sed -n 's/^version = "\(.*\)"/\1/p')
[ "$(wasm-bindgen --version 2> /dev/null || true)" = "wasm-bindgen $wants" ] || cargo install wasm-bindgen-cli --version "$wants" --locked
out=$work/page
rm -rf "$out"
mkdir -p "$out"
"$bun" "$here/page-licences.ts" "$src" "$out/licences.json"
# (the channel of a release: without it the page shows what is there for its makers)
export OPENCODE_RUNE_BUILD_CHANNEL=stable OPENCODE_RUNE_WINDOW_TITLE="Glyd Code" OPENCODE_RUNE_VERSION=${TAG#v}
# (their list of the page's parts has each one's packed size where the command brotli is on the computer, and the build's name is made of that list: nothing reads the sizes, and
# they are left out wherever it is built)
export RUNE_SPLIT_SKIP_BROTLI=1
CARGO_INCREMENTAL=0 pwsh -NoProfile -File scripts/web.ps1 -NoServe -Out "$out/web"
"$bun" "$here/page-names.ts" --read "$out/web" "$src"
if grep -qE '"brotli_bytes": *[0-9]' "$out/web/split-manifest.json"; then
  echo "glyd code: the page's split-manifest.json has packed sizes in it, which a computer without the command brotli leaves out: its sum would hold on some computers alone" >&2
  exit 1
fi
packed=$work/page-$(key).tar.gz
# (build.sh packs each file anew: the page's own packed copies are left out)
tar --format=ustar --sort=name --mtime="@$time" --owner=0 --group=0 --numeric-owner --mode=u=rwX,go=rX -C "$out" --exclude='*.br' --exclude='*.map' --exclude=web/SHA256SUMS -cf - licences.json web | gzip -n > "$packed"
say "$packed, $(wc -c < "$packed" | tr -d ' ') bytes; for page.sum: $(key) $(of "$packed")"
