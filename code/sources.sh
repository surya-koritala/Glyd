#!/bin/bash
# sources.sh FOLDER: the exact sources of the parts of Glyd Code under the LGPL (LGPL.txt), as one file of a release: FOLDER/glyd-code-vVERSION-sources.tar.gz
#
# WebKit, Bun and TinyCC are fetched by git at the commits that LGPL.txt names, so git itself checks every file against them; FFmpeg's archive is held to its
# sha256 there. Of WebKit only the folders that Bun's build takes are packed, of Bun all but its tests, benchmarks and documents. Needs git, curl, tar and xz.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
version=${GLYD_CODE_RELEASE:-$(sed -n 's/^version = "\(.*\)"/\1/p' "$here/../Cargo.toml" | head -1)}
mkdir -p "$1"
out=$(cd "$1" && pwd)
name=glyd-code-v$version-sources
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/$name"

# (one place says what goes in: the text that goes with the program)
named() { grep -oE "$1" "$here/LGPL.txt" | head -1 | grep -oE '[0-9a-f]{40}$|[0-9a-f]{64}$'; }
packed() { tar --exclude=.git --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -C "$1" -cf - . | xz -T0 -6 > "$work/$name/$2"; }
again() { # again COMMAND...: once more after a while where the network broke off, four times at most
  for wait in 5 20 60; do "$@" && return; echo "glyd code: that failed, again in $wait s: $*" >&2; sleep "$wait"; done
  "$@"
}
part() { # part NAME REPOSITORY COMMIT PATTERNS...: that commit's files, only those of the patterns
  local folder=$work/$1 repository=$2 commit=$3
  shift 3
  git init -q "$folder"
  git -C "$folder" config remote.origin.url "$repository"
  git -C "$folder" config remote.origin.promisor true
  git -C "$folder" config remote.origin.partialclonefilter blob:none
  again git -C "$folder" fetch -q --depth 1 --filter=blob:none origin "$commit"
  git -C "$folder" sparse-checkout set --no-cone "$@"
  # (the files themselves come with the checkout)
  again git -C "$folder" -c core.autocrlf=false checkout -q -f FETCH_HEAD
  [ "$(git -C "$folder" rev-parse HEAD)" = "$commit" ]
}

webkit=$(named 'oven-sh/WebKit/tree/[0-9a-f]{40}')
part webkit https://github.com/oven-sh/WebKit "$webkit" '/*' '!/*/' /Source/CMakeLists.txt /Source/cmake/ /Source/JavaScriptCore/ /Source/WTF/ /Source/bmalloc/
packed "$work/webkit" "webkit-$webkit.tar.xz"
bun=$(named 'oven-sh/bun/tree/[0-9a-f]{40}')
part bun https://github.com/oven-sh/bun "$bun" '/*' '!/test/' '!/bench/' '!/docs/'
packed "$work/bun" "bun-$bun.tar.xz"
tinycc=$(grep -oE 'oven-sh/tinycc/archive/[0-9a-f]{40}' "$here/LGPL.txt" | grep -oE '[0-9a-f]{40}$')
part tinycc https://github.com/oven-sh/tinycc "$tinycc" '/*'
packed "$work/tinycc" "tinycc-$tinycc.tar.xz"
ffmpeg=$(grep -oE 'https://ffmpeg.org/releases/ffmpeg-[0-9.]+\.tar\.xz' "$here/LGPL.txt")
sum=$(named 'sha256 [0-9a-f]{64}')
curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "$work/$name/$(basename "$ffmpeg")" "$ffmpeg"
echo "$sum  $work/$name/$(basename "$ffmpeg")" | sha256sum -c --quiet -

cp "$here/LGPL.txt" "$work/$name/"
cat "$here/licences/LGPL-2.0.txt" "$here/licences/LGPL-2.1.txt" >> "$work/$name/LGPL.txt"
(cd "$work/$name" && sha256sum ./*.xz | sed 's|\./||' > SHA256SUMS && cat SHA256SUMS)
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -C "$work" -czf "$out/$name.tar.gz" "$name"
(cd "$out" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "glyd code: $out/$name.tar.gz, $(wc -c < "$out/$name.tar.gz") bytes"
