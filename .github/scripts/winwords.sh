#!/usr/bin/env bash
# The engine's library tests a landing batch's Windows job runs (ci.yml's `changes`: winwords; job windows-paths): reads the paths the batch changes (a
# line each, on stdin, as `git diff --name-only` gives them) and prints the test-name filters, `all` (the whole library), `none` (the program's own code
# alone: its unit tests run in the job anyway), or nothing (no download, file or path code changed: no job).
#   winwords.sh BASE           the paths on stdin; a file's diff against BASE is read for a cfg(windows)/cfg(unix) line
#   winwords.sh --selftest     made-up paths (run by ci.yml's Checks job)
# A path is the pull request author's to choose (a fork's too), and the words reach cargo's command line: a module is named only where its path is lower-case
# letters, digits and underscores in folders (^[a-z0-9_]+(/[a-z0-9_]+)*$, so no word can start with `-`, hold a space, a glob or `..`); any other path that
# would name one makes it `all`. A diff that cannot be read counts as one with the line (fails closed).
set -uo pipefail

# word_of PATH: the filter for one engine file (glyd-engine/src/...rs) whose diff has the line, or `all`
word_of() {
  local m=${1#glyd-engine/src/}
  m=${m%.rs}; m=${m%/mod}
  case "$m" in lib | main) echo all; return ;; esac
  if [[ "$m" =~ ^[a-z0-9_]+(/[a-z0-9_]+)*$ ]]; then echo "${m//\//::}::"; else echo all; fi
}

# has_cfg BASE PATH: the file's diff has a cfg(windows)/cfg(unix) line (or cannot be read)
has_cfg() {
  local d
  d=$(git diff --no-renames -U0 "$1" HEAD -- "$2" 2> /dev/null) || return 0
  grep -Eq '^[-+].*cfg!?\(.*\b(windows|unix)\b' <<< "$d"
}

main() {
  local base=$1 f words=""
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    case "$f" in
      # (git quotes a path with a control character or a byte outside ASCII: never read as a module)
      \"*) case "$f" in *glyd-engine/* | *src/* | *glyd-net/*) words="$words all" ;; esac; continue ;;
    esac
    case "$f" in
      glyd-engine/src/hub.rs | glyd-engine/src/gguf*.rs | glyd-engine/src/quantized.rs | glyd-engine/src/net.rs | glyd-net/src/*)
        words="$words hub:: gguf quantized:: net::" ;;
    esac
    # (the icon's program has code of its own for each system: its unit tests are the job's anyway)
    case "$f" in glyd-tray/*) words="$words none" ;; esac
    case "$f" in glyd-engine/src/*.rs | src/*.rs | glyd-net/src/*.rs) ;; *) continue ;; esac
    if [ "${CFG_ALL:-}" = 1 ] || has_cfg "$base" "$f"; then
      case "$f" in
        glyd-engine/src/*) words="$words $(word_of "$f")" ;;
        glyd-net/src/*) words="$words hub:: net::" ;;
        src/*) words="$words none" ;;
      esac
    fi
  done
  set -f
  local w out="" seen=" "
  for w in $words; do
    [ "$w" = all ] && { echo all; return 0; }
    case "$seen" in *" $w "*) continue ;; esac
    seen="$seen$w "
    out="$out $w"
  done
  out=${out# }
  if [ -z "$out" ]; then return 0; fi
  # (`none` only where nothing else is asked)
  if [ "$out" != none ]; then out=$(tr ' ' '\n' <<< "$out" | grep -vx none | sort | xargs); fi
  echo "$out"
}

selftest() {
  local bad=0
  check() { # expected, paths...
    local got; got=$(printf '%s\n' "${@:2}" | CFG_ALL=1 main HEAD)
    [ "$got" = "$1" ] || { echo "winwords selftest: expected '$1', got '$got' for: ${*:2}"; bad=1; }
  }
  check "gguf hub:: net:: quantized::" glyd-engine/src/hub.rs
  check "server::unix::" glyd-engine/src/server/unix.rs
  check "dynamic:: dynamic::range::" glyd-engine/src/dynamic/mod.rs glyd-engine/src/dynamic/range.rs
  check all glyd-engine/src/lib.rs
  check none src/update.rs
  check none glyd-tray/src/ui/windows.rs
  check "plan::" src/update.rs glyd-engine/src/plan.rs
  check "" docs/x.md
  # (a name the author chose: never a word of its own)
  check all "glyd-engine/src/a b.rs"
  check all "glyd-engine/src/--skip x.rs"
  check all "glyd-engine/src/-x.rs"
  check all "glyd-engine/src/*.rs"
  check all 'glyd-engine/src/a?.rs'
  check all "glyd-engine/src/../x.rs"
  check all "glyd-engine/src/Hub.rs"
  check all '"glyd-engine/src/a\nb.rs"'
  check all "glyd-engine/src/a/.rs"
  [ "$bad" = 0 ] && echo "winwords: every path gives its words, and a name with a space, a dash, a glob, .., upper case or a newline gives all"
  return "$bad"
}

case "${1:-}" in
  --selftest) selftest ;;
  "") echo "usage: winwords.sh BASE < paths | winwords.sh --selftest" >&2; exit 2 ;;
  *) main "$1" ;;
esac
