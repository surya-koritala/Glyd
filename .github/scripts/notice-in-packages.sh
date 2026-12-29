#!/usr/bin/env bash
# NOTICE, the credits of the work of others in Glyd, in every package of a release: the Apache License (section 4(d)) asks whoever passes such a work on to
# pass its notices on, and the programs and the packages of GPU kernels hold code written after others'.
#
#   notice-in-packages.sh DIR         opens every .tar.gz, .zip and .whl in DIR and fails where one does not hold the repository's NOTICE, byte for byte, at its
#                                     top or in its one folder (a wheel: in its licenses), and where DIR has no package (release.yml: jobs release and rocm)
#   notice-in-packages.sh --selftest  made-up packages (ci.yml's Checks job runs it)
#
# Glyd Code's sources.tar.gz and AMD's HIP runtime are not opened: they hold the work of others with their own licences and nothing of Glyd's.
set -euo pipefail

# the packages in $1 against the file $2
check() {
  local dir=$1 notice=$2 p names at opened=0 bad=0
  [ -s "$notice" ] || { echo "::error::$notice is not there: the packages cannot be held to it"; return 1; }
  for p in "$dir"/*.tar.gz "$dir"/*.zip "$dir"/*.whl; do
    [ -f "$p" ] || continue
    case "${p##*/}" in glyd-code-*-sources.tar.gz | glyd-hip-runtime-*.tar.gz) continue ;; esac
    opened=$((opened + 1))
    case "$p" in
      *.tar.gz) names=$(tar -tzf "$p") || names="" ;;
      *) names=$(unzip -Z1 "$p") || names="" ;;
    esac
    # (its own place alone: the notices of a part of it, deeper inside, are not these)
    at=$(grep -E '^(\./)?([^/]+/)?NOTICE$|^[^/]+\.dist-info/licenses/NOTICE$' <<< "$names") || at=""
    if [ -z "$at" ]; then
      echo "::error::${p##*/} does not hold NOTICE"
      bad=1
    elif ! member "$p" "$at" | cmp -s - "$notice"; then
      echo "::error::${p##*/}: its $at is not the repository's NOTICE"
      bad=1
    fi
  done
  [ "$opened" != 0 ] || { echo "::error::no package in $dir: nothing was checked"; return 1; }
  [ "$bad" = 0 ] || return 1
  echo "$opened packages opened, each with the repository's NOTICE"
}

# the file $2 of the package $1
member() {
  case "$1" in
    *.tar.gz) tar -xzOf "$1" "$2" ;;
    *) unzip -p "$1" "$2" ;;
  esac
}

selftest() {
  local d fails=0
  d=$(mktemp -d)
  # shellcheck disable=SC2064
  trap "rm -rf '$d'" EXIT
  echo "the credits" > "$d/NOTICE"
  # tarball FILE NAME=TEXT...: a .tar.gz of these files
  tarball() {
    local file=$1 f; shift
    rm -rf "$d/t"; mkdir -p "$d/t"
    for f in "$@"; do mkdir -p "$(dirname "$d/t/${f%%=*}")"; echo "${f#*=}" > "$d/t/${f%%=*}"; done
    (cd "$d/t" && tar -czf "$file" *)
  }
  # case_ EXIT "WORDS IT SAYS" "WHAT IT IS" FOLDER
  case_() {
    local got=0 said
    said=$(check "$4" "$d/NOTICE" 2>&1) || got=1
    if [ "$got" = "$1" ] && grep -qF "$2" <<< "$said"; then echo "ok: $3"; else echo "FAILED: $3 (exit $got, wanted $1 with '$2'): $said"; fails=1; fi
  }
  mkdir -p "$d/good" "$d/none" "$d/other" "$d/deep" "$d/empty" "$d/sources" "$d/broken" "$d/zips" "$d/badzip"
  tarball "$d/good/glyd-v1-linux.tar.gz" "glyd-v1-linux/glyd=x" "glyd-v1-linux/NOTICE=the credits"
  tarball "$d/good/glyd-backend-v1.tar.gz" "kernels.fatbin=x" "NOTICE=the credits"
  tarball "$d/good/glyd-code-v1-sources.tar.gz" "theirs/COPYING=x"
  case_ 0 "2 packages opened" "a tarball with its folder and one without; Glyd Code's sources are not opened" "$d/good"
  cp "$d/good/glyd-v1-linux.tar.gz" "$d/none/"
  tarball "$d/none/glyd-engine-v1-linux.tar.gz" "glyd-engine-v1-linux/glyd=x" "glyd-engine-v1-linux/LICENSE=x"
  case_ 1 "glyd-engine-v1-linux.tar.gz does not hold NOTICE" "one of two packages without it" "$d/none"
  tarball "$d/other/glyd-v1-linux.tar.gz" "glyd-v1-linux/NOTICE=the credits of another commit"
  case_ 1 "is not the repository's NOTICE" "a package with another text" "$d/other"
  tarball "$d/deep/glyd-v1-linux.tar.gz" "glyd-v1-linux/third_party/NOTICE=the credits"
  case_ 1 "does not hold NOTICE" "the notices of a part alone" "$d/deep"
  echo "no archive" > "$d/broken/glyd-v1-linux.tar.gz"
  case_ 1 "does not hold NOTICE" "a file that is no archive" "$d/broken"
  case_ 1 "nothing was checked" "a folder with no package" "$d/empty"
  cp "$d/good/glyd-code-v1-sources.tar.gz" "$d/sources/"
  case_ 1 "nothing was checked" "Glyd Code's sources alone" "$d/sources"
  if command -v unzip > /dev/null; then
    # (written here as they are, so that no program that makes zips is needed: g-1.dist-info/licenses/NOTICE, stored; g/glyd.exe and g/NOTICE, compressed; g/LICENSE)
    base64 -d > "$d/zips/g-1-py3-none-any.whl" <<< "UEsDBBQAAAAAAAAAIQAe1LjjDAAAAAwAAAAdAAAAZy0xLmRpc3QtaW5mby9saWNlbnNlcy9OT1RJQ0V0aGUgY3JlZGl0cwpQSwECFAMUAAAAAAAAACEAHtS44wwAAAAMAAAAHQAAAAAAAAAAAAAApIEAAAAAZy0xLmRpc3QtaW5mby9saWNlbnNlcy9OT1RJQ0VQSwUGAAAAAAEAAQBLAAAARwAAAAAA"
    base64 -d > "$d/zips/g.zip" <<< "UEsDBBQAAAAIAAAAIQCDFtyMAwAAAAEAAAAKAAAAZy9nbHlkLmV4ZasAAFBLAwQUAAAACAAAACEAHtS44w4AAAAMAAAACAAAAGcvTk9USUNFK8lIVUguSk3JLCnmAgBQSwECFAMUAAAACAAAACEAgxbcjAMAAAABAAAACgAAAAAAAAAAAAAApIEAAAAAZy9nbHlkLmV4ZVBLAQIUAxQAAAAIAAAAIQAe1LjjDgAAAAwAAAAIAAAAAAAAAAAAAACkgSsAAABnL05PVElDRVBLBQYAAAAAAgACAG4AAABfAAAAAAA="
    base64 -d > "$d/badzip/g.zip" <<< "UEsDBBQAAAAAAAAAIQCDFtyMAQAAAAEAAAAJAAAAZy9MSUNFTlNFeFBLAQIUAxQAAAAAAAAAIQCDFtyMAQAAAAEAAAAJAAAAAAAAAAAAAACkgQAAAABnL0xJQ0VOU0VQSwUGAAAAAAEAAQA3AAAAKAAAAAAA"
    case_ 0 "2 packages opened" "a wheel and a zip" "$d/zips"
    case_ 1 "g.zip does not hold NOTICE" "a zip without it" "$d/badzip"
  else
    echo "NOT TRIED: a wheel and a zip (no unzip on this machine)"
  fi
  [ "$fails" = 0 ] || return 1
  echo "notice-in-packages.sh: the self-test passed"
}

case "${1:-}" in
  --selftest) selftest ;;
  "") echo "usage: notice-in-packages.sh DIR | notice-in-packages.sh --selftest" >&2; exit 2 ;;
  *) check "$1" "$(cd "$(dirname "$0")/../.." && pwd)/NOTICE" ;;
esac
