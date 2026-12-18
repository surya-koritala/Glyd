#!/usr/bin/env bash
# A job's warm start on a Linux runner started from the project's CI image (image-linux.sh), run from the checkout by .github/actions/pc-job: target/
# becomes the image's build NAME (/home/runner/warm/NAME: main at the image's commit, built at this checkout's path with the job's own commands), and
# every tracked file whose mode and content (git's blob id) are the ones the image was built from gets the time the image gave it, older than that
# build; any other file keeps its checkout time. Cargo then takes as fresh what was built from unchanged sources and builds only what changed since
# the image (the rule of `cargo xtask ci-restore-mtimes`, which must itself be built before it can run). Writes warm=true to GITHUB_OUTPUT when it
# did; a machine without the build (the plain Ubuntu image) changes nothing and the job builds from nothing.
#
#   warm-target.sh NAME          (in the checkout; GLYD_WARM_DIR: another place than /home/runner/warm)
# GLYD_WARM_COPY (a machine of several runners, handoff's start-cpu.sh): the pristine builds are there, and NAME is first copied from it to
# GLYD_WARM_DIR/NAME, the path it was built at, as a copy-on-write copy (XFS reflink: instant): each job builds in its own copy, so no job's build is
# ever taken as another's, and the pristine build stays main's.
set -euo pipefail
name=${1:?the name of the build (pc-job keep-target)}
warm=${GLYD_WARM_DIR:-/home/runner/warm}
if [ -n "${GLYD_WARM_COPY:-}" ]; then
  # (resolved once: the machine may swap a newer build of main in under the name (a link) while this job copies; every file below is then of one build)
  src=$(readlink -f "$GLYD_WARM_COPY")
  # (an earlier job's copy is never used: it holds that job's build of its own sources)
  rm -rf "${warm:?}/$name" "$warm/sources" "$warm/t0"
  if [ -d "$src/$name" ] && [ -s "$src/sources" ] && [ -s "$src/t0" ]; then
    mkdir -p "$warm"
    cp -a --reflink=always "$src/$name" "$warm/$name"
    cp "$src/sources" "$src/t0" "$warm/"; cp "$src/commit" "$warm/" 2> /dev/null || true
  fi
fi
if [ ! -d "$warm/$name" ] || [ ! -s "$warm/sources" ] || [ ! -s "$warm/t0" ]; then
  echo "no warm build '$name' on this machine: target/ is the checkout's own"
  exit 0
fi
t0=$(cat "$warm/t0")
rm -rf target
ln -s "$warm/$name" target
# (`MODE BLOB STAGE<tab>PATH`, NUL-ended, as `git ls-files -s -z` gave them in the image: a record the same here names a file that is as it was built)
same=$(mktemp)
trap 'rm -f "$same"' EXIT
LC_ALL=C comm -12 -z <(LC_ALL=C sort -z "$warm/sources") <(git ls-files -s -z | LC_ALL=C sort -z) | cut -z -f2- > "$same"
xargs -0 -r touch -m -d "@$t0" -- < "$same"
# (and every other tracked file the time of now, which is after the build was made: a checkout older than the build (a runner's workspace kept from an
# earlier job, made before the machine's warm build ended) left a changed file older than the build, and cargo took the build of main's file as fresh:
# a test ran against main's code, not the branch's (the soak, 2026-12-18))
other=$(mktemp)
trap 'rm -f "$same" "$other"' EXIT
LC_ALL=C comm -23 -z <(git ls-files -z | LC_ALL=C sort -z) <(LC_ALL=C sort -z "$same") > "$other"
now=$(date +%s)
[ "$now" -gt "$(stat -c %Y "$warm/$name" 2> /dev/null || echo 0)" ] || now=$(( $(stat -c %Y "$warm/$name") + 1 ))
xargs -0 -r touch -m -d "@$now" -- < "$other"
kept=$(tr -cd '\0' < "$same" | wc -c)
all=$(git ls-files -z | tr -cd '\0' | wc -c)
echo "target/ is the image's build '$name' (main at $(cut -c1-10 "$warm/commit" 2> /dev/null || echo '?')): $kept of $all files as built, $((all - kept)) new or changed since"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "warm=true" >> "$GITHUB_OUTPUT"; fi
