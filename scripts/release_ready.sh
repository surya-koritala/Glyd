#!/usr/bin/env bash
# Is a commit ready to be tagged as a release of glyd? Run before tagging:
#
#     scripts/release_ready.sh 0.30.0 [COMMIT]      # COMMIT: default HEAD (needs git, curl and gh signed in; it compiles nothing)
#
# It says, of COMMIT: CI's (ci.yml) result on that exact commit, in a push, the nightly run or a run by hand (on the commit, or on main naming it: gh
# workflow run ci.yml --ref main -f commit=COMMIT, which no push stops): the runs that hold the slow tier (Windows, aarch64 Linux, macOS, the minimum
# Rust, the recorded plans, the release build, HIP and the kernels' compile), which a pull request's and a merge queue's runs do not (release.yml refuses
# a tag whose commit CI has not passed so; .github/scripts/ci-passed.sh), whether its version files say the version (the check of `cargo xtask bump-version
# --check`, xtask/src/bump_version.rs, read here in shell from COMMIT's own files so that nothing is built: release.yml's first job and ci.yml still run
# the tool itself), whether every commit since the last release is signed off (.github/scripts/signed-off.sh), whether the tag exists already elsewhere, and
# says whether glyd VERSION is on PyPI already (release.yml publishes the wheels of the glyd program on the tag; no other package is published, and nothing
# goes to crates.io). scripts/release.sh tag runs it before it tags.
# Exit 0: ready to tag.
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n '2,14p' "$0"; exit 2; }
cd "$(dirname "$0")/.."
sha=$(git rev-parse --verify "${2:-HEAD}^{commit}")
here=surya-koritala/Glyd
ready=true
no() { ready=false; echo "  NOT READY: $*"; }

# CI on a commit: "success" (a push's, the nightly's or a by-hand run, with the slow tier; a pull request's run tests a merge, not the commit, and runs
# the fast gate only, as a merge queue's does), or its latest run (.github/scripts/ci-passed.sh, which the release workflows run too)
ci() { bash .github/scripts/ci-passed.sh "$1" "$here" || true; }

# The version as the files spell it: Python's (0.26.0rc3) and Cargo's (0.26.0-rc.3); X.Y.Z, or X.Y.Z with rcN, aN or bN (alpha, beta; a leading v, and `-` or
# `.` between the parts, are allowed), as `bump-version --py` takes it. Sets py, cargo and pre (whether it is a pre-release).
spell() {
  local re='^v?([0-9]+)\.([0-9]+)\.([0-9]+)([-.]?(alpha|a|beta|b|rc)[-.]?([0-9]+))?$'
  [[ "$1" =~ $re ]] || { echo "release_ready.sh: '$1' is not a version here: X.Y.Z, or X.Y.Z with rcN, aN or bN" >&2; exit 1; }
  local v=$((10#${BASH_REMATCH[1]})).$((10#${BASH_REMATCH[2]})).$((10#${BASH_REMATCH[3]})) word
  py=$v cargo=$v pre=false
  if [ -n "${BASH_REMATCH[4]}" ]; then
    pre=true
    case "${BASH_REMATCH[5]}" in a | alpha) word=alpha py=${v}a$((10#${BASH_REMATCH[6]})) ;; b | beta) word=beta py=${v}b$((10#${BASH_REMATCH[6]})) ;; *) word=rc py=${v}rc$((10#${BASH_REMATCH[6]})) ;; esac
    cargo=$v-$word.$((10#${BASH_REMATCH[6]}))
  fi
}

# One file of COMMIT, as it is there
at() { git show "$sha:$1" 2> /dev/null; }

# Where COMMIT's file $1 holds a version: what follows $2 at a line's start, up to the first $3, where $4 follows it (one version a line)
# (xtask/src/bump_version.rs, `Code::find`)
found() { at "$1" | awk -v head="$2" -v stop="$3" -v tail="$4" 'index($0, head) == 1 { r = substr($0, length(head) + 1); i = index(r, stop); if (i > 1 && substr(r, i, length(tail)) == tail) print substr(r, 1, i - 1) }'; }

# Cargo.lock's four entries of glyd's own crates: the version line under each name line
locked() { at Cargo.lock | awk 'prev ~ /^name = "glyd(-engine|-gpu|-store)?"$/ && index($0, "version = \"") == 1 { r = substr($0, 12); i = index(r, "\""); if (i > 1) print substr(r, 1, i - 1) } { prev = $0 }'; }

# What is wrong with the versions in COMMIT's files (every file must say the version, in its own spelling; for a release the docs and the CHANGELOG say it too),
# one a line; none where they agree (xtask/src/bump_version.rs, `problems`)
problems() {
  # (file, ecosystem, expected matches; then the lines: what the reader of the file is asked for)
  check() { # FILE ECOSYSTEM(py|cargo) EXPECTED  (the versions found, one a line, on the standard input)
    local want n=0 v
    [ "$2" = py ] && want=$py || want=$cargo
    while IFS= read -r v; do
      n=$((n + 1))
      [ "$v" = "$want" ] || echo "$1: $v, expected $want"
    done
    [ "$n" = "$3" ] || echo "$1: $n matches of its version line, expected $3 (this script's table is out of date)"
    return 0
  }
  at Cargo.toml > /dev/null || { echo "Cargo.toml: not in this commit"; return 0; }
  found Cargo.toml 'version = "' '"' '"' | check Cargo.toml cargo 1
  found glyd-store/Cargo.toml 'version = "' '"' '"' | check glyd-store/Cargo.toml cargo 1
  found glyd-store/Cargo.toml 'glyd = { version = "' '"' '"' | check glyd-store/Cargo.toml cargo 1
  found Cargo.toml 'glyd-engine = { path = "glyd-engine", version = "' '"' '"' | check Cargo.toml cargo 1
  found glyd-gpu/Cargo.toml 'version = "' '"' '"' | check glyd-gpu/Cargo.toml cargo 1
  found glyd-engine/Cargo.toml 'version = "' '"' '"' | check glyd-engine/Cargo.toml cargo 1
  locked | check Cargo.lock cargo 4
  found scripts/install.sh 'GLYD_VERSION="${GLYD_VERSION:-' '}' '}"' | check scripts/install.sh py 1
  found scripts/install.ps1 "\$GlydVersion = if (\$env:GLYD_VERSION) { \$env:GLYD_VERSION } else { '" "'" "' }" | check scripts/install.ps1 py 1
  $pre && return 0
  # a release: the docs name it where they name the current release, and the CHANGELOG has its heading
  local line
  line=$(at ROADMAP.md | grep -E '^## Where it stands \(v[0-9.]+, [0-9]{4}-[0-9]{2}-[0-9]{2}\)$' | head -1 || true)
  [[ "$line" == "## Where it stands (v$py, "* ]] || echo "ROADMAP.md: does not name v$py (${line:-the text this script looks for is gone})"
  line=$(at docs/index.html | grep -oE 'Rust, C ABI, CLI; v[0-9.]+, [A-Z][a-z]+ [0-9]{4}\.' | head -1 || true)
  [[ "$line" == "Rust, C ABI, CLI; v$py, "* ]] || echo "docs/index.html: does not name v$py (${line:-the text this script looks for is gone})"
  # (counted, not `grep -q`: that stops reading at the first match, which `git show` meets as a closed pipe, a failure under pipefail)
  line=$(at CHANGELOG.md | grep -cE "^## v$py — [0-9]{4}-[0-9]{2}-[0-9]{2}\$" || true)
  [ "${line:-0}" -ge 1 ] || echo "CHANGELOG.md: no heading '## v$py — DATE' (still Unreleased?)"
}

spell "$1"

echo "$here at ${sha:0:12} ($(git log -1 --format=%s "$sha")), release v$py:"
c=$(ci "$sha"); echo "  CI: $c"
[ "$c" = success ] || no "CI with its slow tier has not succeeded on this commit (a newer push to main stops an older run's slow jobs): run it in full by hand, which no push stops (gh workflow run ci.yml --ref main -f commit=$sha), and check again when it has passed"
# A tag is never moved, so a commit without its sign-off is found before it: CI asks a pull request's commits alone, not those of a release branch
last=$(git describe --tags --match 'v[0-9]*' --abbrev=0 "$sha^" 2> /dev/null || true)
if [ -z "$last" ]; then no "no release's tag before this commit: git fetch --tags"
elif said=$(bash .github/scripts/signed-off.sh "$last" "$sha" 2>&1); then echo "  signed off: every commit since $last"
else echo "$said" | sed 's/^/    /'; no "not every commit since $last is signed off"
fi
# Glyd Code's page: the sum a release holds it to stands in code/page.sum by the key of what the page is made of (release.yml's job glyd-code-page stops without it)
# (the key is said by the commit's own script, so it is run for a commit of main or of a release branch of this repository alone, and with none of the caller's environment)
ours() { local b; for b in $(git for-each-ref --format='%(refname)' refs/remotes/origin/main 'refs/remotes/origin/release-*'); do git merge-base --is-ancestor "$sha" "$b" && return 0; done; return 1; }
if ! git show "$sha:code/page.sum" > /dev/null 2>&1; then :
elif ! ours; then no "the commit is on neither origin/main nor an origin/release-* branch: git fetch, or push its branch"
else
  at=$(mktemp -d); mkdir "$at/home"; git archive "$sha" code | tar -xf - -C "$at"
  key=$(cd "$at" && env -i PATH="$PATH" HOME="$at/home" bash code/page.sh key); rm -r "$at"
  if git show "$sha:code/page.sum" | grep -q "^$key "; then echo "  Glyd Code's page: code/page.sum has the sum of $key"
  else no "code/page.sum has no sum for Glyd Code's page as it is ($key): gh workflow run release.yml --ref BRANCH -f task=glyd-code builds it and says the line to write there"; fi
fi
bad=$(problems)
if [ -z "$bad" ]; then
  echo "  version files agree: Cargo $cargo, Python $py$($pre || echo '; the docs name it')"
else
  echo "  version files disagree:"; echo "$bad" | sed 's/^/    /'; no "the version files do not say v$py"
fi
t=$(gh api "repos/$here/commits/v$py" --jq .sha 2>/dev/null || true)
if [[ "$t" =~ ^[0-9a-f]{40}$ ]]; then
  [ "$t" = "$sha" ] && echo "  (tag v$py exists already, at this commit)" || no "tag v$py exists already in $here at ${t:0:12}, not at this commit"
fi
echo "glyd $py on PyPI (release.yml publishes the program's wheels on this tag; nothing goes to crates.io):"
if curl -fsS -o /dev/null "https://pypi.org/pypi/glyd/$py/json" 2>/dev/null; then echo "  on PyPI already"; else echo "  not on PyPI yet: the tag publishes it"; fi

if $ready; then echo "READY: tag v$py at $sha"; else echo "not ready to tag v$py"; exit 1; fi
