#!/usr/bin/env bash
# A job's warm start on a Linux runner started from the project's CI image (image-linux.sh), run from the checkout by .github/actions/pc-job: target/
# becomes the image's build NAME (/home/runner/warm/NAME: main at the image's commit, built at this checkout's path with the job's own commands), and
# every tracked file whose mode and content (git's blob id) are the ones the image was built from gets the time the image gave it, older than that
# build; any other file keeps its checkout time. Cargo then takes as fresh what was built from unchanged sources and builds only what changed since
# the image (the rule of `cargo xtask ci-restore-mtimes`, which must itself be built before it can run). Writes warm=true to GITHUB_OUTPUT when it
# did; a machine without the build (the plain Ubuntu image) changes nothing and the job builds from nothing.
#
#   warm-target.sh NAME          (in the checkout; GLYD_WARM_DIR: another place than /home/runner/warm)
set -euo pipefail
name=${1:?the name of the build (pc-job keep-target)}
warm=${GLYD_WARM_DIR:-/home/runner/warm}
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
kept=$(tr -cd '\0' < "$same" | wc -c)
all=$(git ls-files -z | tr -cd '\0' | wc -c)
echo "target/ is the image's build '$name' (main at $(cut -c1-10 "$warm/commit" 2> /dev/null || echo '?')): $kept of $all files as built, $((all - kept)) new or changed since"
if [ -n "${GITHUB_OUTPUT:-}" ]; then echo "warm=true" >> "$GITHUB_OUTPUT"; fi
