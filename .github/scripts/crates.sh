#!/usr/bin/env bash
# Which of the workspace's crates a change reaches: ci.yml's `changes` runs a crate's tests only where the change reaches it.
#
#   crates.sh BASE < CHANGED         prints the workspace crates the changed files reach (one a line), `all`, or `none` (it reaches no crate)
#   crates.sh --safe BASE < CHANGED  the same, failing closed: where the reading fails or prints nothing, `all` (ci.yml's `changes` runs this)
#   crates.sh --selftest             made-up lock files and changes (ci.yml's Checks job runs it)
#
# A file under a crate's directory reaches that crate; a change of Cargo.lock reaches the crates whose dependencies (all of them, every kind, as the lock
# file lists them) hold a package whose entry changed between BASE's Cargo.lock and the checkout's; and a crate reaches every workspace crate that depends
# on it. A file of no crate that a build reads (the root Cargo.toml, .cargo/, rust-toolchain.toml, deny.toml, the root crate's files) is taken as reaching
# the crates its rule says; any file the table does not know reaches `all`, so a new kind of file costs time, never a check. Documentation, changelog
# entries, the workflows and the tools of other languages reach none.
set -euo pipefail

# lock FILE: one line a package, "NAME@VERSION<tab>SOURCE CHECKSUM<tab>DEP DEP ..." (a dependency as the lock names it: NAME, or NAME@VERSION)
lock() {
  awk '
    function flush() { if (name != "") printf "%s@%s\t%s %s\t%s\n", name, version, source, checksum, deps; name = ""; version = ""; source = ""; checksum = ""; deps = ""; indeps = 0 }
    /^\[\[package\]\]/ { flush(); next }
    /^name = / { name = $3; gsub(/"/, "", name); next }
    /^version = / { version = $3; gsub(/"/, "", version); next }
    /^source = / { source = $3; next }
    /^checksum = / { checksum = $3; next }
    /^dependencies = \[/ { indeps = 1; next }
    indeps && /^\]/ { indeps = 0; next }
    indeps { d = $0; gsub(/[",]/, "", d); sub(/^ +/, "", d); n = split(d, p, " "); deps = deps (deps == "" ? "" : " ") (n >= 2 ? p[1] "@" p[2] : p[1]); next }
    END { flush() }
  ' "$1"
}

# the workspace's crates of a lock (the packages with no source), NAME@VERSION
members() { awk -F'\t' '$2 == " " { print $1 }' "$1"; }

# reached LOCK CHANGED...: the members of LOCK whose closure holds a package of CHANGED (NAME@VERSION or NAME)
reached() {
  local l=$1; shift
  awk -F'\t' -v changed="$*" '
    BEGIN { n = split(changed, c, " "); for (i = 1; i <= n; i++) { hit[c[i]] = 1; split(c[i], nv, "@"); hitname[nv[1]] = 1 } }
    { split($1, nv, "@"); key[NR] = $1; nm[NR] = nv[1]; byname[nv[1]] = byname[nv[1]] " " $1; deps[$1] = $3; member[$1] = ($2 == " ") }
    END {
      for (k in deps) {
        # (a walk of the closure of k; a dependency named without its version is every package of that name)
        delete seen; delete stack; top = 0; stack[++top] = k; found = 0
        while (top > 0 && !found) {
          x = stack[top--]; if (x in seen) continue; seen[x] = 1
          if (x != k && (x in hit)) { found = 1; break }
          if (x != k) { split(x, xv, "@"); if ((xv[1] in hitname) && !(x in deps)) { found = 1; break } }
          m = split(deps[x], ds, " ")
          for (i = 1; i <= m; i++) {
            d = ds[i]
            if (index(d, "@")) { stack[++top] = d } else { q = split(byname[d], bs, " "); for (j = 1; j <= q; j++) stack[++top] = bs[j] }
          }
        }
        if (member[k] && found) { split(k, kv, "@"); print kv[1] }
      }
    }' "$l"
}

# the crate a path is in (its workspace name), `none`, `root` (a file of the build), or `all`
crate_of() {
  case "$1" in
    # (the engine's build puts it in the packages of kernels that `glyd backend export` writes: glyd-engine/src/backend.rs)
    NOTICE) echo glyd-engine ;;
    # (the pages whose commands the engine's tests read and run: glyd-engine/tests/moving_pages.rs)
    docs/guide/src/from-*.md) echo glyd-engine ;;
    *.md | docs/* | changelog.d/* | research/* | benchmarks/* | cards/* | tools/* | ibis/* | winget/* | docker/* | deploy/* | site/* | .github/* | LICENSE* | .gitignore | .gitattributes) echo none ;;
    # (files the engine takes by their path, with no edge to their crates in Cargo.lock: glyd-engine/src/lib.rs, src/net.rs)
    glyd-store/src/bucket.rs) echo "glyd-store glyd-engine" ;;
    glyd-net/src/net.rs) echo "glyd-net glyd-engine" ;;
    src/cmdtable.rs) echo "glyd glyd-engine" ;;
    glyd-engine-c/*) echo glyd-engine-c ;;
    glyd-engine/*) echo glyd-engine ;;
    glyd-store/*) echo glyd-store ;;
    glyd-gpu/*) echo glyd-gpu ;;
    glyd-net/*) echo glyd-net ;;
    glyd-tray/*) echo glyd-tray ;;
    xtask/*) echo xtask ;;
    starlings/crates/*/*) local r=${1#starlings/crates/}; echo "${r%%/*}" ;;
    starlings/fuzz/*) echo none ;;
    starlings/*) echo starlings-cli ;;
    fuzz/*) echo none ;;
    # (the root crate, glyd: its sources, tests, benches, examples and build script)
    src/* | tests/* | benches/* | examples/* | build.rs) echo glyd ;;
    Cargo.lock) echo lock ;;
    *) echo all ;;
  esac
}

main() {
  local base=$1 f c out="" all=false lockchanged=false
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    c=$(crate_of "$f")
    case "$c" in
      none) ;;
      all) all=true ;;
      lock) lockchanged=true ;;
      *) out="$out $c" ;;
    esac
  done
  if [ "$all" = true ]; then echo all; return 0; fi
  local tmp; tmp=$(mktemp -d); trap 'rm -rf "$tmp"' RETURN
  [ -f Cargo.lock ] || { echo all; return 0; }
  lock Cargo.lock > "$tmp/head"
  if [ "$lockchanged" = true ]; then
    if git show "$base:Cargo.lock" > "$tmp/base.lock" 2> /dev/null; then
      lock "$tmp/base.lock" > "$tmp/base"
      # (the packages whose entry is not the same in both: added, removed, or of another version, source, checksum or dependencies)
      local changed
      changed=$(sort "$tmp/base" "$tmp/head" | uniq -u | cut -f1 | sort -u | xargs)
      if [ -n "$changed" ]; then out="$out $(reached "$tmp/head" $changed | xargs) $(reached "$tmp/base" $changed | xargs)"; fi
    else
      echo all; return 0
    fi
  fi
  # (a crate reaches the workspace's crates that depend on it)
  local named
  named=$(for c in $out; do members "$tmp/head" | grep "^$c@" || true; done | xargs)
  if [ -n "$named" ]; then out="$out $(reached "$tmp/head" $named | xargs)"; fi
  out=$(for c in $out; do echo "$c"; done | sort -u)
  if [ -n "$out" ]; then echo "$out"; else echo none; fi
}

# --safe: an answer that is not a list of crates, `all` or `none` (the reading failed, or said nothing) is `all`: a check is never skipped because the
# reading went wrong. CRATES_INNER (the self-test's) names the script to run in place of this one.
safe() {
  local base=$1 ans
  if ! ans=$(bash "${CRATES_INNER:-$0}" "$base"); then echo "crates.sh: the reading failed: all" >&2; echo all; return 0; fi
  ans=$(echo $ans)
  if [ -z "$ans" ] || ! [[ "$ans" =~ ^[a-z0-9_\ -]+$ ]]; then echo "crates.sh: no answer that names crates ('$ans'): all" >&2; echo all; return 0; fi
  echo "$ans"
}

selftest() {
  local d; d=$(mktemp -d); trap 'rm -rf "$d"' RETURN
  bad() { echo "crates selftest: $*" >&2; exit 1; }
  cat > "$d/a.lock" <<'L'
version = 4

[[package]]
name = "glyd"
version = "0.40.0"
dependencies = [
 "glyd-store",
 "serde",
]

[[package]]
name = "glyd-engine"
version = "0.40.0"
dependencies = [
 "glyd-net",
 "rand 0.9.0",
]

[[package]]
name = "glyd-net"
version = "0.1.0"
dependencies = [
 "ureq",
]

[[package]]
name = "glyd-store"
version = "0.40.0"
dependencies = [
 "glyd-net",
]

[[package]]
name = "starlings-cli"
version = "0.1.0"
dependencies = [
 "rand 0.8.5",
 "tokio",
]

[[package]]
name = "rand"
version = "0.8.5"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "aa"

[[package]]
name = "rand"
version = "0.9.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "bb"

[[package]]
name = "serde"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "cc"

[[package]]
name = "tokio"
version = "1.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "dd"

[[package]]
name = "ureq"
version = "3.0.0"
source = "registry+https://github.com/rust-lang/crates.io-index"
checksum = "ee"
L
  git -C "$d" init -q && git -C "$d" -c user.name=t -c user.email=t@t commit -q --allow-empty -m base
  cp "$d/a.lock" "$d/Cargo.lock" && git -C "$d" add Cargo.lock && git -C "$d" -c user.name=t -c user.email=t@t commit -q -m lock
  local self=$0
  [[ "$self" = /* ]] || self="$PWD/$self"
  # case: a change of tokio (Starlings' alone) reaches starlings-cli alone
  sed 's/checksum = "dd"/checksum = "dx"/' "$d/a.lock" > "$d/Cargo.lock"
  out=$(cd "$d" && echo Cargo.lock | bash "$self" HEAD | xargs)
  [ "$out" = starlings-cli ] || bad "tokio changed: want starlings-cli, got '$out'"
  # case: rand 0.9.0 changed reaches glyd-engine alone (starlings-cli has rand 0.8.5)
  sed 's/checksum = "bb"/checksum = "bx"/' "$d/a.lock" > "$d/Cargo.lock"
  out=$(cd "$d" && echo Cargo.lock | bash "$self" HEAD | xargs)
  [ "$out" = glyd-engine ] || bad "rand 0.9.0 changed: want glyd-engine, got '$out'"
  # case: ureq changed reaches glyd-net and every crate that depends on it
  sed 's/checksum = "ee"/checksum = "ex"/' "$d/a.lock" > "$d/Cargo.lock"
  out=$(cd "$d" && echo Cargo.lock | bash "$self" HEAD | xargs)
  [ "$out" = "glyd glyd-engine glyd-net glyd-store" ] || bad "ureq changed: want glyd glyd-engine glyd-net glyd-store, got '$out'"
  # case: a file of glyd-net reaches its dependents; a doc reaches nothing; an unknown file reaches all
  cp "$d/a.lock" "$d/Cargo.lock"
  out=$(cd "$d" && printf 'glyd-net/src/lib.rs\ndocs/x.md\n' | bash "$self" HEAD | xargs)
  [ "$out" = "glyd glyd-engine glyd-net glyd-store" ] || bad "glyd-net changed: want its dependents, got '$out'"
  # case: the client of a bucket is the store's file and the engine's too
  out=$(cd "$d" && echo glyd-store/src/bucket.rs | bash "$self" HEAD | xargs)
  case " $out " in *" glyd-engine "*) ;; *) bad "bucket.rs changed: want glyd-engine among them, got '$out'" ;; esac
  # case: NOTICE is in the engine's build, LICENSE in none
  out=$(cd "$d" && echo NOTICE | bash "$self" HEAD | xargs)
  [ "$out" = glyd-engine ] || bad "NOTICE changed: want glyd-engine, got '$out'"
  # case: a page whose commands the engine's tests run reaches the engine
  out=$(cd "$d" && echo docs/guide/src/from-ollama.md | bash "$self" HEAD | xargs)
  [ "$out" = glyd-engine ] || bad "a page of commands changed: want glyd-engine, got '$out'"
  out=$(cd "$d" && echo LICENSE | bash "$self" HEAD | xargs)
  [ "$out" = none ] || bad "LICENSE changed: want none, got '$out'"
  out=$(cd "$d" && printf 'docs/x.md\nchangelog.d/a.md\n' | bash "$self" HEAD | xargs)
  [ "$out" = none ] || bad "docs alone: want none, got '$out'"
  # (--safe: a reading that fails or says nothing is all; a good one passes through)
  printf '#!/bin/bash\nexit 3\n' > "$d/fails.sh"; printf '#!/bin/bash\nexit 0\n' > "$d/silent.sh"; printf '#!/bin/bash\necho "glyd: oops"\n' > "$d/garbled.sh"
  for inner in fails silent garbled; do
    out=$(cd "$d" && echo glyd-net/src/lib.rs | CRATES_INNER="$d/$inner.sh" bash "$self" --safe HEAD 2> /dev/null | xargs)
    [ "$out" = all ] || bad "--safe with a reading that $inner: want all, got '$out'"
  done
  out=$(cd "$d" && printf 'docs/x.md\n' | bash "$self" --safe HEAD | xargs)
  [ "$out" = none ] || bad "--safe, docs alone: want none, got '$out'"
  out=$(cd "$d" && printf 'starlings/crates/starlings-cli/src/main.rs\n' | bash "$self" --safe HEAD | xargs)
  [ "$out" = starlings-cli ] || bad "--safe, a Starlings file: want starlings-cli, got '$out'"
  # (a base whose Cargo.lock cannot be read, with the lock changed: all)
  out=$(cd "$d" && printf 'Cargo.lock\n' | bash "$self" --safe 0000000000000000000000000000000000000000 | xargs)
  [ "$out" = all ] || bad "a base that cannot be read: want all, got '$out'"
  out=$(cd "$d" && printf 'docs/x.md\nscripts/new_thing.sh\n' | bash "$self" HEAD | xargs)
  [ "$out" = all ] || bad "an unknown file: want all, got '$out'"
  out=$(cd "$d" && printf 'starlings/crates/starlings-cli/src/main.rs\n' | bash "$self" HEAD | xargs)
  [ "$out" = starlings-cli ] || bad "a Starlings file: want starlings-cli, got '$out'"
  echo "crates selftest: a lock change reaches the crates whose closure holds it (by version where the lock names two), a crate its dependents, a page of commands the engine, other docs nothing, an unknown file all;"
  echo "  --safe answers all where the reading fails, says nothing or names no crates"
}

case "${1:-}" in
  --selftest) selftest ;;
  --safe) safe "${2:?crates.sh --safe BASE}" ;;
  "") sed -n '2,6p' "$0"; exit 2 ;;
  *) main "$1" ;;
esac
