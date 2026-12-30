#!/usr/bin/env bash
# The steps of a Glyd release that are done by hand (RELEASING.md); the release itself is one run of .github/workflows/release.yml, which the tag starts.
#
#     scripts/release.sh tag VERSION NOTES [COMMIT]   tag COMMIT (default origin/main) as vVERSION, once scripts/release_ready.sh says READY; push the tag;
#                                                     the release page as a draft with NOTES as its notes (the pipeline publishes it when its files are there)
#     scripts/release.sh files VERSION                the pull request of Formula/glyd.rb and the winget manifests, from the tag run's artifact release-files, and of
#                                                     docs/surface-released.txt, the tag's docs/surface.txt: what the next release is checked against
#                                                     (signed off by you, auto-merge on)
#     scripts/release.sh tap VERSION                  Formula/glyd.rb of that artifact into the tap, surya-koritala/homebrew-glyd, committed as this clone's own git
#                                                     user (user.name and user.email of this repository's config, which the tap's fresh clone is given)
#     scripts/release.sh check VERSION                the install check of the published release, Homebrew included, by hand; its run polled every 3 minutes
#                                                     to its end (exit 0 where it succeeded)
#
# --dry-run (anywhere) prints each command and runs nothing that writes. It needs git, gh signed in and curl; run it from a clone of this repository.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=surya-koritala/Glyd
TAP=surya-koritala/homebrew-glyd
die() { echo "release.sh: $*" >&2; exit 1; }
usage() { sed -n '2,14p' "$0"; exit 2; }
DRY=false
POLL=180 # seconds between two questions to the API about a run (check): never less than 3 minutes
args=()
for a in "$@"; do if [ "$a" = --dry-run ]; then DRY=true; else args+=("$a"); fi; done
set -- "${args[@]+"${args[@]}"}"
[ $# -ge 2 ] || usage
step=$1 V=${2#v}
[[ "$V" =~ ^[0-9]+\.[0-9]+\.[0-9]+((rc|a|b)[0-9]+)?$ ]] || die "$2 is not a version (X.Y.Z, or X.Y.ZrcN)"
T=v$V
run() { printf '  +'; printf ' %q' "$@"; echo; $DRY || "$@"; }

# The tag run of release.yml for vVERSION: its id, once it has one
tag_run() { gh run list -R "$REPO" -w release.yml --branch "$T" --event push --limit 1 --json databaseId --jq '.[0].databaseId // empty'; }

# The artifact release-files of the tag's run, in a folder of its own: its path
release_files() {
  local id d
  id=$(tag_run); [ -n "$id" ] || die "no run of release.yml for $T"
  d=$(mktemp -d)
  gh run download "$id" -R "$REPO" -n release-files -D "$d" > /dev/null || die "run $id has no artifact release-files yet (its job release-files has not passed)"
  [ -f "$d/Formula/glyd.rb" ] && [ -d "$d/winget/manifests/g/Glyd/Glyd/$V" ] || die "run $id's release-files has no formula or winget manifests of $V"
  grep -q "^  version \"$V\"$" "$d/Formula/glyd.rb" || die "run $id's formula is not of $V"
  echo "$d"
}

# The tag's stable surface, under a first line that names the tag, into the file $1
released_surface() { { echo "# $T" && git show "$T:docs/surface.txt"; } > "$1"; }

case "$step" in
  tag)
    [ $# -ge 3 ] || usage
    notes=$3; [ -s "$notes" ] || die "no notes in $notes"
    run git fetch -q origin main --tags
    sha=$(git rev-parse --verify "${4:-origin/main}^{commit}")
    scripts/release_ready.sh "$V" "$sha" || die "not ready to tag $T at $sha (above)"
    run git tag -a "$T" "$sha" -m "$T"
    run git push origin "refs/tags/$T"
    run gh release create "$T" -R "$REPO" --draft --verify-tag --title "$T" --notes-file "$notes"
    echo "the tag starts .github/workflows/release.yml: gh run list -R $REPO -w release.yml --branch $T, then gh run watch RUN -R $REPO"
    ;;
  files)
    d=$(release_files)
    br=release-files-$V
    wt=$(mktemp -d)/glyd
    run git fetch -q origin main --tags
    run git worktree add -q -b "$br" "$wt" origin/main
    run cp "$d/Formula/glyd.rb" "$wt/Formula/glyd.rb"
    run mkdir -p "$wt/winget/manifests/g/Glyd/Glyd"
    run cp -R "$d/winget/manifests/g/Glyd/Glyd/$V" "$wt/winget/manifests/g/Glyd/Glyd/"
    run released_surface "$wt/docs/surface-released.txt"
    run git -C "$wt" add Formula/glyd.rb docs/surface-released.txt "winget/manifests/g/Glyd/Glyd/$V"
    run git -C "$wt" commit -s -q -m "glyd $V: Homebrew formula, winget manifests and the released surface"
    run git -C "$wt" push -q origin "HEAD:refs/heads/$br"
    run gh pr create -R "$REPO" --base main --head "$br" --title "glyd $V: Homebrew formula, winget manifests and the released surface" \
      --body "Formula/glyd.rb and winget/manifests/g/Glyd/Glyd/$V/, regenerated from release $T's own files by its release run (job release-files) and checked there; docs/surface-released.txt is the tag's docs/surface.txt."
    run gh pr merge "$br" -R "$REPO" --auto --squash
    run git worktree remove "$wt"
    ;;
  tap)
    d=$(release_files)
    t=$(mktemp -d)/tap
    # (the tap's clone is fresh: a machine with no global git identity cannot commit in it, so it is given this repository's own, the one `git commit -s` signs off
    # with here; nothing is written into the script)
    name=$(git config user.name || true) email=$(git config user.email || true)
    if [ -z "$name" ] || [ -z "$email" ]; then
      $DRY || die "no git user.name and user.email in this repository's config: set them (git config user.name ...), the tap's commit is made and signed off as that user"
      echo "  (a dry run: this repository has no git user.name and user.email, which the tap's commit takes from here)" >&2
    fi
    run gh repo clone "$TAP" "$t" -- -q
    run git -C "$t" config user.name "$name"
    run git -C "$t" config user.email "$email"
    run cp "$d/Formula/glyd.rb" "$t/Formula/glyd.rb"
    run git -C "$t" commit -s -q -am "glyd $V"
    run git -C "$t" push -q origin HEAD:main
    ;;
  check)
    # (not `gh run watch`, which asks the API every 3 seconds: the run is looked up once, then asked after every POLL seconds, 3 minutes, for up to 2 hours)
    by_hand() { gh run list -R "$REPO" -w release.yml --branch main --event workflow_dispatch --limit 20 --json databaseId --jq '.[].databaseId'; }
    before=" $($DRY || by_hand | tr '\n' ' ') "
    run gh workflow run release.yml -R "$REPO" --ref main -f task=install-check -f "tag=$T"
    $DRY && exit 0
    # (the run this dispatch started: the by-hand run that was not there before it; found after 30 seconds, else asked for again after every $POLL)
    id='' pause=30
    for _ in 1 2 3 4; do
      sleep "$pause"; pause=$POLL
      for n in $(by_hand); do
        case "$before" in *" $n "*) ;; *) id=$n; break ;; esac
      done
      [ -z "$id" ] || break
    done
    [ -n "$id" ] || die "no new run of release.yml after the dispatch: gh run list -R $REPO -w release.yml"
    echo "the install check of $T: run $id (https://github.com/$REPO/actions/runs/$id), asked after every $POLL seconds"
    for _ in $(seq 40); do
      state=$(gh run view "$id" -R "$REPO" --json status,conclusion --jq '.status + " " + .conclusion') || state=
      echo "  $(date -u +%H:%M:%SZ) ${state:-the run could not be read}"
      case "$state" in
        "completed success") exit 0 ;;
        completed*)
          gh run view "$id" -R "$REPO" --json jobs --jq '.jobs[] | select(.conclusion != "success" and .conclusion != "skipped") | "  " + .name + ": " + .conclusion' || true
          die "the install check of $T did not succeed: gh run view $id -R $REPO --log-failed" ;;
      esac
      sleep "$POLL"
    done
    die "the install check of $T is still running after 2 hours: gh run view $id -R $REPO"
    ;;
  *) usage ;;
esac
