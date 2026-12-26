#!/usr/bin/env bash
# Builds one of docker/Dockerfile's images from release VERSION's files and checks it on a machine with no GPU given to the container:
#   bash docker/check.sh gpu|gpu-cuda13|cpu|rocm VERSION [TAG]      (TAG: the local name, default glyd-image)
# glyd --version is the release, a file goes through glyd and back, and glyd doctor (and, in the gpu image, glyd serve on 0.0.0.0 with no key) say what
# they need. The release pipeline (.github/workflows/release.yml, job docker) runs it for each image and architecture before anything is pushed, and ci.yml
# where a pull request changes docker/.
#   GLYD_RELEASE_DIR  a folder with the release's files in place of the GitHub release (the pipeline's rehearsal, whose files are its run's): fetch.sh
#                     lays them out here, their signatures and sha256 checked, and the image's fetch stage is that layout (a named build context)
#   GLYD_VERIFY_REF   with GLYD_RELEASE_DIR: the ref the release workflow that signed them ran for (default refs/tags/vVERSION)
#   GLYD_FETCHED      a folder laid out as fetch.sh does (out/rocm), in place of a release's files: the AMD build, which no release has yet
#   GLYD_NOTICE       the repository's NOTICE (a whole path): the image must hold it, byte for byte, beside each licence. Not set, nothing is asked: the images
#                     of the releases before it was packed hold none
set -euo pipefail
target=${1:?gpu, gpu-cuda13, cpu or rocm}
v=${2:?the release version, e.g. 0.37.0}
tag=${3:-glyd-image}
fail() { printf 'docker check: %s\n' "$*" >&2; exit 1; }
cd "$(dirname "$0")"
# (the version as Cargo spells it, which glyd --version prints: 0.39.0rc2 is 0.39.0-rc.2)
sv=$(sed -E 's/^([0-9]+\.[0-9]+\.[0-9]+)rc([0-9]+)$/\1-rc.\2/; s/^([0-9]+\.[0-9]+\.[0-9]+)a([0-9]+)$/\1-alpha.\2/; s/^([0-9]+\.[0-9]+\.[0-9]+)b([0-9]+)$/\1-beta.\2/' <<< "$v")

if [ -n "${GLYD_RELEASE_DIR:-}" ]; then
  fetched=$(mktemp -d)
  GLYD_VERSION="$v" GLYD_RELEASE_URL="file://$GLYD_RELEASE_DIR" GLYD_OUT="$fetched/out" sh fetch.sh
  docker build -f Dockerfile --target "$target" --build-arg "GLYD_VERSION=$v" --build-context "fetch=$fetched" -t "$tag" .
elif [ -n "${GLYD_FETCHED:-}" ]; then
  docker build -f Dockerfile --target "$target" --build-arg "GLYD_VERSION=$v" --build-context "fetch=$GLYD_FETCHED" -t "$tag" .
else
  docker build -f Dockerfile --target "$target" --build-arg "GLYD_VERSION=$v" -t "$tag" .
fi
docker image ls "$tag"

if [ -n "${GLYD_NOTICE:-}" ]; then
  # (the engine's images are made of two tarballs, each with its own; the AMD build is one)
  case "$target" in gpu*) held='NOTICE NOTICE-engine' ;; *) held=NOTICE ;; esac
  for f in $held; do
    docker run --rm --entrypoint cat "$tag" "/usr/local/lib/glyd/$f" | cmp - "$GLYD_NOTICE" || fail "the $target image's $f is not there or is not the repository's NOTICE"
  done
fi
docker run --rm "$tag" --version
[ "$(docker run --rm "$tag" --version | head -n 1)" = "glyd $sv" ] || fail "the image's glyd --version is not glyd $sv"
docker run --rm --entrypoint sh "$tag" -c 'printf "glyd image check %.0s" $(seq 1 300) > /tmp/a && glyd --max /tmp/a -o /tmp/a.glyd && glyd -d /tmp/a.glyd -o /tmp/b && cmp /tmp/a /tmp/b' \
  || fail "a file does not go through the image's glyd and back"
rc=0; out=$(docker run --rm "$tag" doctor 2>&1) || rc=$?
echo "$out"
# (grep -q and head quit before the writer has finished, and under pipefail a pipe that breaks fails the pipeline: "write /dev/stdout: broken pipe" failed the gpu check at random,
# so each reads the text from a variable by a here-string, and no pipe has a reader that leaves early)
if [ "$target" = rocm ]; then
  # (AMD's runtime is whole in the image: every library it names is there, and the program opens it and is told that there is no GPU)
  missing=$(docker run --rm --entrypoint sh "$tag" -c 'ldd /opt/rocm/lib/libamdhip64.so.7' | grep 'not found' || true)
  [ -z "$missing" ] || fail "the image's HIP runtime lacks libraries: $missing"
  ! grep -q 'libamdhip64' <<< "$out" || fail "glyd doctor did not open the image's HIP runtime"
fi
if [ "$target" != cpu ]; then
  ver=$(docker run --rm "$tag" --version)
  grep -q '^engine: linked' <<< "$ver" || fail "the gpu image's glyd has no engine linked"
  # (since 0.38.0 a machine with no GPU runs models on the CPU backend: doctor says "none found" and exits 0; before, "none usable" and 1)
  { [ "$rc" = 0 ] || [ "$rc" = 1 ]; } && grep -qE '^  GPU +none (usable|found)' <<< "$out" || fail "glyd doctor (exit $rc) did not say there is no GPU here"
  out=$(docker run --rm "$tag" serve Qwen/Qwen3.8-27B --host 0.0.0.0 2>&1 || true)
  head -n 2 <<< "$out"
  grep -q 'GLYD_API_KEY' <<< "$out" || fail "glyd serve on 0.0.0.0 with no key did not ask for one"
  # (a platform runs the image with `serve` alone, as SageMaker's `docker run IMAGE serve` does: the model and the address are the environment's, and the start
  # reaches the same refusal the flags reach)
  out=$(docker run --rm -e GLYD_MODEL=Qwen/Qwen3.8-27B -e GLYD_HOST=0.0.0.0 "$tag" serve 2>&1 || true)
  head -n 2 <<< "$out"
  grep -q 'GLYD_API_KEY' <<< "$out" || fail "glyd serve alone, the address in the environment and no key, did not ask for one"
else
  [ "$rc" = 127 ] && grep -q 'engine is not installed here' <<< "$out" || fail "glyd doctor (exit $rc) of the cpu image did not say the engine is elsewhere"
fi
echo "docker check: the $target image of $v is ok"
