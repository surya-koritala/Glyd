#!/bin/bash
# Glyd Code: OpenCode (MIT, https://github.com/anomalyco/opencode) at a pinned tag, with the patches of this folder.
#
#   code/build.sh [TARGET]      linux-x64, linux-arm64, darwin-arm64 or windows-x64: the machine it runs on
#
# Fetches the source and checks its sum, applies patches/ in their order (one purpose each, said in its first lines), copies files/ in, builds the
# colouring files in (colours.ts), builds the program, looks at the names it says (names.ts) and at the licences of all that went in (licences.ts), and
# packs it under the name and with the layout that `glyd update --glyd-code` expects (src/bin/glyd/update.rs: code_asset): target/glyd-code/
# glyd-code-vVERSION-SYSTEM.tar.gz (.zip for Windows), with its .sha256. Any step that fails stops it. Needs git, curl, tar and the Bun named in pin.
# BUN_PROGRAM and OPENTUI_LIBRARY name copies of your own (LGPL.txt). GLYD_CODE_RELEASE names another version of Glyd than Cargo.toml's (release.yml).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(dirname "$here")
. "$here/pin"
work=${GLYD_CODE_WORK:-$root/target/glyd-code}
target=${1:-linux-x64}
version=${GLYD_CODE_RELEASE:-$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/Cargo.toml" | head -1)}
case $target in
  linux-x64) system=linux-x86_64 ;;
  linux-arm64) system=linux-aarch64 ;;
  darwin-arm64) system=macos-arm64 ;;
  windows-x64) system=windows-x86_64 ;;
  *) echo "glyd code: no target $target" >&2; exit 2 ;;
esac
bun=${BUN_PROGRAM:-bun}

say() { echo "glyd code: $*"; }
stop() { say "$*" >&2; exit 1; }
sum() { if command -v sha256sum > /dev/null; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1; }

have=$("$bun" --version 2> /dev/null || true)
[ "$have" = "$BUN" ] || stop "needs Bun $BUN, and this is ${have:-none}"
[ -n "$version" ] || stop "no version in Cargo.toml"
mkdir -p "$work"

archive=$work/source-$COMMIT.tar.gz
[ -f "$archive" ] || { curl -fsSL --retry 3 -o "$archive.part" "https://codeload.github.com/anomalyco/opencode/tar.gz/$COMMIT" && mv "$archive.part" "$archive"; }
got=$(gzip -dc "$archive" | sum)
[ "$got" = "$SOURCE" ] || { rm -f "$archive"; stop "the source of OpenCode $TAG has the sha256 $got, not $SOURCE"; }

src=$work/src
rm -rf "$src"
mkdir -p "$src"
tar -xzf "$archive" -C "$src" --strip-components 1
for patch in "$here"/patches/*.patch; do
  # (without the ceiling git takes the tree for a part of the repository around it and skips every file)
  GIT_CEILING_DIRECTORIES=$work git -C "$src" apply --whitespace=nowarn "$patch" || stop "$(basename "$patch") does not apply to OpenCode $TAG"
  say "$(basename "$patch") applied"
done
if [ -d "$here/files" ]; then
  (cd "$here/files" && find . -type f) | while read -r file; do
    [ ! -e "$src/$file" ] || stop "files/$file is in OpenCode's own source: that is a patch's work"
    mkdir -p "$(dirname "$src/$file")"
    cp "$here/files/$file" "$src/$file"
  done
fi
"$bun" "$here/colours.ts" "$src" "$work/colours"

export CI=1 HUSKY=0 OPENCODE_CHANNEL=latest OPENCODE_VERSION=${TAG#v} OPENCODE_TARGET=$target GLYD_CODE_VERSION=$version
(cd "$src" && "$bun" install --frozen-lockfile --filter '@opencode/cli')
if [ -n "${OPENTUI_LIBRARY:-}" ]; then
  # (a person's own copy of the terminal library: LGPL.txt. The file is replaced, not written over: it is a link into Bun's store)
  library=$(find "$src/node_modules" -path "*/@opentui/core-*/*opentui.*" -type f \( -name '*.so' -o -name '*.dylib' -o -name '*.dll' \))
  [ -f "$library" ] || stop "no terminal library, or more than one: $library"
  rm "$library"
  cp "$OPENTUI_LIBRARY" "$library"
  say "the terminal library is $OPENTUI_LIBRARY"
fi
(cd "$src/packages/cli" && "$bun" run script/build.ts --skip-web-ui --skip-install)

dist=$src/packages/cli/dist
program=$(find "$dist" -path '*/bin/glyd-code*' -type f)
[ -f "$program" ] || stop "no program in $dist"
"$bun" "$here/names.ts" "$program"
name=glyd-code-v$version-$system
out=$work/$name
rm -rf "$out"
mkdir -p "$out"
cp "$program" "$out/"
cp "$root/LICENSE" "$out/LICENSE" # (Glyd's: the patches and files of this folder)
cp "$root/NOTICE" "$out/NOTICE"   # (Glyd's credits, which name OpenCode)
cp "$src/LICENSE" "$out/LICENSE-OpenCode"
licence=$work/bun-licence-$BUN.md
[ -f "$licence" ] || { curl -fsSL --retry 3 -o "$licence.part" "https://raw.githubusercontent.com/oven-sh/bun/bun-v$BUN/LICENSE.md" && mv "$licence.part" "$licence"; }
[ "$(sum < "$licence")" = "$BUN_LICENCE_SUM" ] || { rm -f "$licence"; stop "the licence of Bun $BUN is another than the one read"; }
BUN_LICENCE=$licence "$bun" "$here/licences.ts" "$src" "$dist/inputs.json" "$work/colours/licences.json" "$out/LICENSES.txt"
if [ "$target" = windows-x64 ]; then
  packed=$out.zip
  rm -f "$packed"
  # (Windows' own tar writes a .zip; the one of Git's shell, which comes first there, does not)
  (cd "$work" && "${SYSTEMROOT:-/c/Windows}/System32/tar.exe" -a -cf "$name.zip" "$name")
else
  packed=$out.tar.gz
  tar -czf "$packed" -C "$work" "$name"
fi
(cd "$work" && echo "$(sum < "$packed")  $(basename "$packed")" > "$packed.sha256")
size=$(wc -c < "$packed" | tr -d ' ')
# (glyd code says this size before it asks: glyd-engine/src/code.rs, SIZE)
said=$(sed -n 's/^const SIZE: &str = "about \([0-9]*\) MB";$/\1/p' "$root/glyd-engine/src/code.rs")
[ -n "$said" ] || stop "glyd-engine/src/code.rs names no size"
if [ $((size / 1000000)) -lt $((said * 4 / 5)) ] || [ $((size / 1000000)) -gt $((said * 6 / 5)) ]; then stop "$packed is $size bytes, and glyd code says about $said MB"; fi
say "$packed, $size bytes, Glyd $version on OpenCode $TAG"
