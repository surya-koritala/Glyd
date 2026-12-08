#!/usr/bin/env bash
# Builds one of docker/Dockerfile's images from release VERSION's files and checks it on a machine with no GPU given to the container:
#   bash docker/check.sh gpu|cpu VERSION [TAG]      (TAG: the local name, default glyd-image)
# glyd --version is the release, a file goes through glyd and back, and glyd doctor (and, in the gpu image, glyd serve on 0.0.0.0 with no key) say what
# they need. .github/workflows/docker.yml runs it for each image and architecture before anything is pushed.
set -euo pipefail
target=${1:?gpu or cpu}
v=${2:?the release version, e.g. 0.37.0}
tag=${3:-glyd-image}
fail() { printf 'docker check: %s\n' "$*" >&2; exit 1; }
cd "$(dirname "$0")"

docker build -f Dockerfile --target "$target" --build-arg "GLYD_VERSION=$v" -t "$tag" .
docker image ls "$tag"

docker run --rm "$tag" --version
[ "$(docker run --rm "$tag" --version | head -n 1)" = "glyd $v" ] || fail "the image's glyd --version is not glyd $v"
docker run --rm --entrypoint sh "$tag" -c 'printf "glyd image check %.0s" $(seq 1 300) > /tmp/a && glyd --max /tmp/a -o /tmp/a.glyd && glyd -d /tmp/a.glyd -o /tmp/b && cmp /tmp/a /tmp/b' \
  || fail "a file does not go through the image's glyd and back"
rc=0; out=$(docker run --rm "$tag" doctor 2>&1) || rc=$?
echo "$out"
# (grep -q and head quit before the writer has finished, and under pipefail a pipe that breaks fails the pipeline: "write /dev/stdout: broken pipe" failed the gpu check at random,
# so each reads the text from a variable by a here-string, and no pipe has a reader that leaves early)
if [ "$target" = gpu ]; then
  ver=$(docker run --rm "$tag" --version)
  grep -q '^engine: linked' <<< "$ver" || fail "the gpu image's glyd has no engine linked"
  # (since 0.38.0 a machine with no GPU runs models on the CPU backend: doctor says "none found" and exits 0; before, "none usable" and 1)
  { [ "$rc" = 0 ] || [ "$rc" = 1 ]; } && grep -qE '^  GPU +none (usable|found)' <<< "$out" || fail "glyd doctor (exit $rc) did not say there is no GPU here"
  out=$(docker run --rm "$tag" serve Qwen/Qwen3.8-27B --host 0.0.0.0 2>&1 || true)
  head -n 2 <<< "$out"
  grep -q 'GLYD_API_KEY' <<< "$out" || fail "glyd serve on 0.0.0.0 with no key did not ask for one"
else
  [ "$rc" = 127 ] && grep -q 'engine is not installed here' <<< "$out" || fail "glyd doctor (exit $rc) of the cpu image did not say the engine is elsewhere"
fi
echo "docker check: the $target image of $v is ok"
