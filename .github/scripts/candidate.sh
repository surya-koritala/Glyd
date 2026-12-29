#!/usr/bin/env bash
# The candidate of a release: a run of release.yml by hand (-f task=candidate) on the release's commit, before its tag, that builds the release's files with their real
# version on GitHub's own machines, signs them, and installs them as users do, while CI's full run tests the same commit. The tag's run publishes those files and builds
# none (release.yml, the job `promote`), and it takes them only where every check here holds.
#
#   candidate.sh find COMMIT [REPO]           the newest candidate of COMMIT that passed: its run's id (exit 0); why there is none (exit 1); why GitHub could
#                                             not be read (exit 2)
#   candidate.sh run RUN COMMIT [REPO]        is RUN such a candidate of COMMIT? Prints its branch. (this repository's release.yml, started by hand as a candidate on main or a
#                                             release-* branch at COMMIT itself, passed whole; every job of it on GitHub's machines but the install on the GPU machine, which
#                                             makes nothing a release has)
#   candidate.sh files DIR RUN COMMIT BRANCH VERSION [REPO]
#                                             are the files in DIR the ones RUN built from COMMIT, all of them and no other? DIR has the run's release files and its two lists,
#                                             SHA256SUMS (signed by release.yml) and SHA256SUMS-engine (by release-gpu.yml). For each list GitHub's build provenance of the run is
#                                             verified (gh attestation verify: the workflow, the branch, the commit, a machine of GitHub's, the run's own address), and the
#                                             names and sha256 it is signed over have to be the list's and the files', one for one. Prints each list's sha256.
#   candidate.sh --selftest                   the three on made-up runs and files, with a gh of the test's own (ci.yml's Checks)
# REPO: default GITHUB_REPOSITORY, else surya-koritala/Glyd. It needs gh, signed in or with GH_TOKEN, and jq.
set -euo pipefail
no() { echo "candidate.sh: $*" >&2; exit 1; }
unread() { echo "candidate.sh: cannot read $* (gh)" >&2; exit 2; }
sum() { if command -v sha256sum > /dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }
commit() { [[ "$1" =~ ^[0-9a-f]{40}$ ]] || { echo "candidate.sh: not a whole commit (40 hex digits): $1" >&2; exit 2; }; }
title() { echo "Candidate $1"; } # (release.yml's run-name of a candidate)

find_run() { # COMMIT REPO
  local all last
  all=$(gh api "repos/$2/actions/workflows/release.yml/runs?head_sha=$1&event=workflow_dispatch&per_page=100" \
    --jq '.workflow_runs[] | "\(.created_at)\t\(.id)\t\(.status)\t\(.conclusion // "-")\t\(.display_title)"') || unread "the runs of release.yml on $1"
  all=$(awk -F '\t' -v t="$(title "$1")" '$5 == t' <<< "$all" | sort -r)
  [ -n "$all" ] || { echo "no candidate of $1"; exit 1; }
  last=$(awk -F '\t' '$3 == "completed" && $4 == "success" { print $2; exit }' <<< "$all")
  [ -n "$last" ] || { echo "no candidate of $1 has passed; the newest: run $(head -1 <<< "$all" | cut -f 2-4 | tr '\t' ' ')"; exit 1; }
  echo "$last"
}

check_run() { # RUN COMMIT REPO
  local r branch others
  [[ "$1" =~ ^[0-9]+$ ]] || no "$1 is not a run's id"
  r=$(gh api "repos/$3/actions/runs/$1") || unread "run $1"
  is() { local got; got=$(jq -r "$1" <<< "$r"); [ "$got" = "$2" ] || no "run $run: its $3 is $got, not $2"; }
  local run=$1
  is .id "$1" id
  is '.path | split("@")[0]' .github/workflows/release.yml workflow
  is .repository.full_name "$3" repository
  is .head_repository.full_name "$3" "source's repository"
  is .event workflow_dispatch event
  is .display_title "$(title "$2")" title
  is .head_sha "$2" commit
  is '"\(.status) \(.conclusion)"' "completed success" result
  branch=$(jq -r .head_branch <<< "$r")
  [[ "$branch" =~ ^(main|release-[0-9][0-9A-Za-z._-]*)$ ]] || no "run $1 is of $branch, neither main nor a release-* branch"
  others=$(gh api --paginate "repos/$3/actions/runs/$1/jobs?per_page=100&filter=all" \
    --jq '.jobs[] | select((.runner_name // "") != "" and .runner_group_name != "GitHub Actions" and (.name | startswith("Install on the GPU machine") | not)) | "\(.name) (\(.runner_name))"') || unread "run $1's jobs"
  [ -z "$others" ] || no "run $1 had jobs on machines that are not GitHub's: $others"
  echo "$branch"
}

check_files() { # DIR RUN COMMIT BRANCH VERSION REPO
  local dir=$1 run=$2 sha=$3 branch=$4 v=$5 repo=$6 list flow first said listed f t
  t=$(mktemp -d)
  cd "$dir"
  # (every file is in one of the lists, once, and every line of the lists is a file here)
  for f in *; do case "$f" in SHA256SUMS | SHA256SUMS-engine | *.sha256) ;; *) echo "$f" ;; esac; done | sort > "$t/here"
  for list in SHA256SUMS SHA256SUMS-engine; do
    [ -s "$list" ] || no "run $run has no $list"
    ! grep -qvE '^[0-9a-f]{64}  [0-9A-Za-z][0-9A-Za-z._-]*$' "$list" || no "$list has a line that is not a sha256 and a file's name"
  done
  cat SHA256SUMS SHA256SUMS-engine | cut -c 67- | sort > "$t/named"
  diff "$t/named" "$t/here" >&2 || no "the files are not the ones the lists name (above: < listed alone, > here alone)"
  while read -r f; do
    case "$f" in *"-v$v-"* | "glyd-$v-py3-none-"*.whl) ;; *) no "$f is not a file of $v" ;; esac
  done < "$t/named"
  for list in SHA256SUMS SHA256SUMS-engine; do
    sum -c "$list" > "$t/sums" 2>&1 || { grep -v ': OK$' "$t/sums" >&2; no "a file is not the one $list names"; }
  done
  for f in *.sha256; do
    [ -e "$f" ] || continue
    sum -c "$f" > /dev/null 2>&1 || no "${f%.sha256} is not the file $f names"
  done
  # (the provenance: a statement signed for the run, over the name and sha256 of every file of a list. One file's fetches the whole statement.)
  for list in SHA256SUMS SHA256SUMS-engine; do
    if [ "$list" = SHA256SUMS ]; then flow=release.yml; else flow=release-gpu.yml; fi
    first=$(head -1 "$list" | cut -c 67-)
    said=$(gh attestation verify "$first" --repo "$repo" --signer-workflow "$repo/.github/workflows/$flow" --source-ref "refs/heads/$branch" --source-digest "$sha" \
      --deny-self-hosted-runners --format json) || no "$first has no build provenance of $flow on $branch at $sha"
    listed=$(jq -R -s -c 'split("\n") | map(select(. != "") | {name: .[66:], sha256: .[0:64]}) | sort' "$list")
    jq -e --arg run "https://github.com/$repo/actions/runs/$run/attempts/" --argjson listed "$listed" '
      any(.[].verificationResult; (.signature.certificate.runInvocationURI | startswith($run))
        and ([.statement.subject[] | {name, sha256: .digest.sha256}] | sort) == $listed)' <<< "$said" > /dev/null \
      || no "no provenance of run $run is over the files of $list, by their names and sha256"
    echo "$list $(sum "$list" | cut -c 1-64) ($(grep -c . "$list") files, built by run $run from $sha)"
  done
  rm -rf "$t"
}

selftest() {
  local me t sha other run=77 repo=o/r bad=0
  me=$(cd "$(dirname "$0")" && pwd)/$(basename "$0")
  T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
  t=$T sha=$(printf 'a%.0s' $(seq 40)) other=$(printf 'b%.0s' $(seq 40))
  mkdir "$t/bin" "$t/good"
  # (a gh that answers from files: the list of runs, a run, its jobs, and the provenance by the signing workflow's name)
  cat > "$t/bin/gh" <<'G'
#!/usr/bin/env bash
q=. ; for ((i = 1; i <= $#; i++)); do [ "${!i}" != --jq ] || { j=$((i + 1)); q=${!j}; }; done
case "$*" in
  *"attestation verify"*"release-gpu.yml"*) cat "$ANSWERS/att-SHA256SUMS-engine" ;;
  *"attestation verify"*) cat "$ANSWERS/att-SHA256SUMS" ;;
  *"/jobs?"*) jq -r "$q" "$ANSWERS/jobs" ;;
  *"release.yml/runs?"*) jq -r "$q" "$ANSWERS/runs" ;;
  *"actions/runs/"*) jq -r "$q" "$ANSWERS/run" ;;
  *) exit 9 ;;
esac
G
  chmod +x "$t/bin/gh"
  export ANSWERS=$t PATH="$t/bin:$PATH"
  job() { jq -n --arg n "$1" --arg g "$2" '{jobs: [{name: "Plan", runner_name: "GitHub Actions 1", runner_group_name: "GitHub Actions"}, {name: "PyPI", runner_name: "", runner_group_name: ""}, {name: $n, runner_name: "m", runner_group_name: $g}]}' > "$t/jobs"; }
  a_run() { jq -n --arg s "$sha" '{id: 77, path: ".github/workflows/release.yml", repository: {full_name: "o/r"}, head_repository: {full_name: "o/r"}, event: "workflow_dispatch",
      display_title: "Candidate \($s)", head_sha: $s, status: "completed", conclusion: "success", head_branch: "release-1.2.3", created_at: "2026-01-02T00:00:00Z"}' | jq "${1:-.}" > "$t/run"
    jq '{workflow_runs: [., (.id = 78 | .created_at = "2026-01-03T00:00:00Z" | .conclusion = "failure"), (.id = 79 | .created_at = "2026-01-04T00:00:00Z" | .display_title = "Release")]}' "$t/run" > "$t/runs"; }
  yes_() { local what=$1; shift; "$@" > "$t/out" 2>&1 || { echo "selftest: refused: $what"; cat "$t/out"; bad=1; }; }
  no_() { local what=$1 says=$2; shift 2; if "$@" > "$t/out" 2>&1; then echo "selftest: taken: $what"; bad=1; elif ! grep -q -- "$says" "$t/out"; then echo "selftest: $what was refused for another reason:"; cat "$t/out"; bad=1; fi; }

  a_run; job "Install on the GPU machine (first answer)" Default
  yes_ "the candidate that passed, past a newer one that failed and a rehearsal" bash "$me" find "$sha" "$repo"; [ "$(cat "$t/out")" = 77 ] || { echo "selftest: found $(cat "$t/out")"; bad=1; }
  yes_ "a candidate" bash "$me" run "$run" "$sha" "$repo"; [ "$(cat "$t/out")" = release-1.2.3 ] || { echo "selftest: its branch $(cat "$t/out")"; bad=1; }
  no_ "a candidate of another commit" "its title is" bash "$me" run "$run" "$other" "$repo"
  no_ "none of a commit" "no candidate of $other" bash "$me" find "$other" "$repo"
  job "Engine linux-x86_64" Default;                 no_ "a build on another machine" "not GitHub's: Engine linux-x86_64" bash "$me" run "$run" "$sha" "$repo"
  job Site "GitHub Actions"
  a_run '.head_sha = "'"$other"'"';                  no_ "a run at another commit" "its commit is" bash "$me" run "$run" "$sha" "$repo"
  a_run '.conclusion = "failure"';                   no_ "a run that failed" "its result is" bash "$me" run "$run" "$sha" "$repo"
                                                     no_ "none that passed" "has passed" bash "$me" find "$sha" "$repo"
  a_run '.path = ".github/workflows/ci.yml"';        no_ "another workflow's run" "its workflow is" bash "$me" run "$run" "$sha" "$repo"
  a_run '.head_repository.full_name = "x/r"';        no_ "a run of a fork" "source's repository" bash "$me" run "$run" "$sha" "$repo"
  a_run '.head_branch = "try"';                      no_ "a run of another branch" "neither main nor" bash "$me" run "$run" "$sha" "$repo"
  a_run '.display_title = "Release"';                no_ "a rehearsal" "its title is" bash "$me" run "$run" "$sha" "$repo"

  (cd "$t/good" && for f in glyd-v1.2.3-linux.tar.gz glyd-1.2.3-py3-none-any.whl glyd-engine-v1.2.3-linux.tar.gz glyd-core-v1.2.3-windows.zip; do echo "$f" > "$f"; done
    sum glyd-v1.2.3-linux.tar.gz > glyd-v1.2.3-linux.tar.gz.sha256
    sum glyd-1.2.3-py3-none-any.whl glyd-v1.2.3-linux.tar.gz > SHA256SUMS; sum glyd-core-v1.2.3-windows.zip glyd-engine-v1.2.3-linux.tar.gz > SHA256SUMS-engine)
  att() { local l; for l in SHA256SUMS SHA256SUMS-engine; do jq -R -s --arg r "https://github.com/o/r/actions/runs/${1:-77}/attempts/1" 'split("\n") | map(select(. != "") | {name: .[66:], digest: {sha256: .[0:64]}})
      | [{verificationResult: {signature: {certificate: {runInvocationURI: $r}}, statement: {subject: .}}}]' "$t/good/$l" > "$t/att-$l"; done; }
  att
  files() { bash "$me" files "$t/x" "$run" "$sha" release-1.2.3 "${1:-1.2.3}" "$repo"; }
  try() { rm -rf "$t/x"; cp -R "$t/good" "$t/x"; }
  try;                                                                                        yes_ "the files as built" files
  try;                                                                                        no_ "files of another version" "is not a file of 1.2.4" files 1.2.4
  try; echo x >> "$t/x/glyd-core-v1.2.3-windows.zip";                                         no_ "a changed file" "not the one SHA256SUMS-engine names" files
  try; echo x > "$t/x/glyd-v1.2.3-more.tar.gz";                                               no_ "a file no list has" "not the ones the lists name" files
  try; rm "$t/x/glyd-1.2.3-py3-none-any.whl";                                                 no_ "a missing file" "not the ones the lists name" files
  try; rm "$t/x/SHA256SUMS-engine";                                                           no_ "a missing list" "has no SHA256SUMS-engine" files
  try; (cd "$t/x" && echo x >> glyd-1.2.3-py3-none-any.whl && sum glyd-1.2.3-py3-none-any.whl glyd-v1.2.3-linux.tar.gz > SHA256SUMS); no_ "a changed file with a list made to fit" "no provenance of run 77" files
  try; (cd "$t/x" && sed 's/^./0/' glyd-v1.2.3-linux.tar.gz.sha256 > s && mv s glyd-v1.2.3-linux.tar.gz.sha256); no_ "another sha256 beside a file" "is not the file" files
  att 78; try;                                                                                no_ "another run's provenance" "no provenance of run 77" files
  att 770; try;                                                                               no_ "the provenance of a run whose number begins alike" "no provenance of run 77" files
  [ "$bad" = 0 ] && echo "candidate.sh: selftest passed (a candidate of the commit and its files are taken; another commit, run, machine, version or file is refused)"
  return "$bad"
}

R=${GITHUB_REPOSITORY:-surya-koritala/Glyd}
case "${1:-} $#" in
  "find 2" | "find 3") commit "$2"; find_run "$2" "${3:-$R}" ;;
  "run 3" | "run 4") commit "$3"; check_run "$2" "$3" "${4:-$R}" ;;
  "files 6" | "files 7") commit "$4"; check_files "$2" "$3" "$4" "$5" "$6" "${7:-$R}" ;;
  "--selftest 1") selftest ;;
  *) sed -n '2,20p' "$0"; exit 2 ;;
esac
