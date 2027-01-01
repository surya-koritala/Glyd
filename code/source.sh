# OpenCode's source as Glyd Code is built from: fetched at the commit of pin, held to its sum, with patches/ and files/ of this folder. Read by build.sh and
# page.sh, not run: it needs $here (this folder) and $work, and leaves the source in $src
# ($source_at, where it is set).
bun=${BUN_PROGRAM:-bun}

say() { echo "glyd code: $*"; }
stop() { say "$*" >&2; exit 1; }
sum() { if command -v sha256sum > /dev/null; then sha256sum; else shasum -a 256; fi | cut -d' ' -f1; }

have=$("$bun" --version 2> /dev/null || true)
[ "$have" = "$BUN" ] || stop "needs Bun $BUN, and this is ${have:-none}"
mkdir -p "$work"

archive=$work/source-$COMMIT.tar.gz
[ -f "$archive" ] || { curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors -o "$archive.part" "https://codeload.github.com/anomalyco/opencode/tar.gz/$COMMIT" && mv "$archive.part" "$archive"; }
got=$(gzip -dc "$archive" | sum)
[ "$got" = "$SOURCE" ] || { rm -f "$archive"; stop "the source of OpenCode $TAG has the sha256 $got, not $SOURCE"; }

src=${source_at:-$work/src}
rm -rf "$src"
mkdir -p "$src"
tar -xzf "$archive" -C "$src" --strip-components 1
for patch in "$here"/patches/*.patch; do
  # (without the ceiling git takes the tree for a part of the repository around it and skips every file)
  GIT_CEILING_DIRECTORIES=$(dirname "$src") git -C "$src" apply --whitespace=nowarn "$patch" || stop "$(basename "$patch") does not apply to OpenCode $TAG"
  say "$(basename "$patch") applied"
done
if [ -d "$here/files" ]; then
  (cd "$here/files" && find . -type f) | while read -r file; do
    [ ! -e "$src/$file" ] || stop "files/$file is in OpenCode's own source: that is a patch's work"
    mkdir -p "$(dirname "$src/$file")"
    cp "$here/files/$file" "$src/$file"
  done
fi
