#!/usr/bin/env bash
# Every commit of a range carries a Signed-off-by line, which certifies the Developer Certificate of Origin (DCO, CONTRIBUTING.md).
#
#   signed-off.sh BASE HEAD    the commits of BASE..HEAD, merges left out; fails and names those without the line
#   signed-off.sh --selftest   made-up commits (ci.yml's Checks job runs it)
#
# A commit that is in a release can't be written anew, so its author may add the line afterwards: a later commit of the same range, by the same author (name and
# address) and signed off by them, has in its message, on a line of its own and with the commit's whole name:
#
#   I, NAME <ADDRESS>, hereby add my Signed-off-by to this commit: COMMIT
#
# It counts for that one commit alone.
set -euo pipefail

author() { git log -1 --format='%an <%ae>' "$1"; }

# the commit of the list $2 that signs off $1 afterwards
afterwards() {
  local c=$1 who n body
  who=$(author "$c")
  for n in $2; do
    [ "$n" != "$c" ] && [ "$(author "$n")" = "$who" ] && git merge-base --is-ancestor "$c" "$n" || continue
    body=$(git log -1 --format=%b "$n")
    grep -qxF "I, $who, hereby add my Signed-off-by to this commit: $c" <<< "$body" && grep -qxF "Signed-off-by: $who" <<< "$body" || continue
    echo "$n"
    return 0
  done
  return 1
}

check() {
  local base=$1 head=$2 commits c n body count=0 bad=0
  commits=$(git log --format=%H --no-merges "$base..$head") || { echo "::error::the commits of $base..$head can't be read"; return 1; }
  for c in $commits; do
    count=$((count + 1))
    body=$(git log -1 --format=%b "$c")
    if grep -q '^Signed-off-by: ' <<< "$body"; then continue; fi
    if n=$(afterwards "$c" "$commits"); then
      echo "$c: signed off afterwards, by ${n:0:12}"
    else
      [ "$bad" = 1 ] || echo "::error::commits without Signed-off-by (git commit -s; see DCO and CONTRIBUTING.md):"
      git log -1 --format='%H %s' "$c"
      bad=1
    fi
  done
  [ "$bad" = 0 ] || return 1
  echo "every commit of $base..$head is signed off ($count)"
}

selftest() {
  local d fails=0 base c me="A Person <a@example.com>" other="B Person <b@example.com>"
  d=$(mktemp -d)
  # shellcheck disable=SC2064
  trap "rm -rf '$d'" EXIT
  export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
  git init -q "$d/r"
  cd "$d/r"
  # commit "NAME <ADDRESS>" SUBJECT [BODY]
  commit() {
    local name=${1%% <*} mail=${1#*<}
    GIT_AUTHOR_NAME=$name GIT_AUTHOR_EMAIL=${mail%>} GIT_COMMITTER_NAME=$name GIT_COMMITTER_EMAIL=${mail%>} git commit -q --allow-empty -m "$2" ${3:+-m "$3"}
  }
  # case_ EXIT "WORDS IT SAYS" "WHAT IT IS": what was committed since the last case
  case_() {
    local got=0 said
    said=$(check "$base" HEAD 2>&1) || got=1
    if [ "$got" = "$1" ] && grep -qF -- "$2" <<< "$said"; then echo "ok: $3"; else echo "FAILED: $3 (exit $got, wanted $1 with '$2'): $said"; fails=1; fi
    base=$(git rev-parse HEAD)
  }
  # without: a commit of $me without the line, its name in $c; note WHO COMMIT: the line that adds it
  without() { commit "$me" "without"; c=$(git rev-parse HEAD); }
  note() { echo "I, $1, hereby add my Signed-off-by to this commit: $2"; }
  commit "$me" "first"
  base=$(git rev-parse HEAD)
  commit "$me" "one" "Signed-off-by: $me"
  commit "$other" "two" $'words\n\nSigned-off-by: '"$other"
  case_ 0 "is signed off (2)" "every commit with the line"
  without; commit "$me" "after" "Signed-off-by: $me"
  case_ 1 "$c without" "one without it"
  without; commit "$me" "added" "$(note "$me" "$c")"$'\n\n'"Signed-off-by: $me"
  case_ 0 "$c: signed off afterwards" "added afterwards by its author"
  without; commit "$other" "added" "$(note "$me" "$c")"$'\n\n'"Signed-off-by: $other"
  case_ 1 "$c without" "added by somebody else in its author's name"
  without; commit "$other" "added" "$(note "$other" "$c")"$'\n\n'"Signed-off-by: $other"
  case_ 1 "$c without" "added by somebody else in their own name"
  without; commit "$me" "added" "$(note "$me" "$c")"
  case_ 1 "$c without" "added by a commit that is not signed off itself"
  without; commit "$me" "added" "$(note "$me" "${c:0:12}")"$'\n\n'"Signed-off-by: $me"
  case_ 1 "$c without" "a commit's short name"
  without; commit "$me" "another"; commit "$me" "added" "$(note "$me" "$c")"$'\n\n'"Signed-off-by: $me"
  case_ 1 "$(git rev-parse HEAD~1) another" "a note for one of two"
  commit "$me" "itself" "$(note "$me" "itself")"
  case_ 1 " itself" "a commit that speaks of itself"
  if (check no-such-commit HEAD) > /dev/null 2>&1; then echo "FAILED: a range that is not there passes"; fails=1; else echo "ok: a range that is not there"; fi
  [ "$fails" = 0 ] || return 1
  echo "signed-off.sh: the self-test passed"
}

case "${1:-}" in
  --selftest) selftest ;;
  *) [ $# = 2 ] && [ -n "$1" ] && [ -n "$2" ] || { echo "usage: signed-off.sh BASE HEAD | signed-off.sh --selftest" >&2; exit 2; }; check "$1" "$2" ;;
esac
