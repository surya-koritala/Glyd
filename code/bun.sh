#!/bin/bash
# bun.sh TARGET FOLDER: the Bun named in pin, from its own release, checked and put into FOLDER (linux-x64, linux-arm64, darwin-arm64 or windows-x64)
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
. "$here/pin"
target=$1
folder=$2
sum=BUN_${target//-/_}
sum=${!sum:?no Bun for $target}
archive=bun-${target/arm64/aarch64}
mkdir -p "$folder"
curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "$folder/$archive.zip" "https://github.com/oven-sh/bun/releases/download/bun-v$BUN/$archive.zip"
got=$(if command -v sha256sum > /dev/null; then sha256sum; else shasum -a 256; fi < "$folder/$archive.zip" | cut -d' ' -f1)
[ "$got" = "$sum" ] || { rm -f "$folder/$archive.zip"; echo "bun.sh: $archive.zip has the sha256 $got, not $sum" >&2; exit 1; }
if command -v unzip > /dev/null; then
  unzip -oqj "$folder/$archive.zip" "$archive/bun*" -d "$folder"
else
  # (Git's shell on Windows has none; Windows' own tar reads a .zip)
  (cd "$folder" && "${SYSTEMROOT:-/c/Windows}/System32/tar.exe" -xf "$archive.zip" --strip-components 1)
fi
rm "$folder/$archive.zip"
"$folder/bun" --version
