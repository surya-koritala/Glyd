#!/bin/sh
# The release's own files for a Docker image (docker/Dockerfile's fetch stage): never built from source. For this machine's architecture it downloads the
# compression program's tarball (glyd, glyd-store) and the engine's (glyd with the engine linked), and the release's SHA-256 lists, SHA256SUMS and
# SHA256SUMS-engine. Each list's Sigstore signature is checked with cosign (the release pinned below, itself checked against its sha256): it must be signed by
# the release workflow that made it (release.yml; release-gpu.yml, the engine's signing piece of it) at this version's tag. Each tarball must then be the file its list names. Anything else stops
# the build. What it lays out:
#   /out/cpu   glyd, glyd-store, LICENSE, NOTICE                      (the compression program)
#   /out/gpu   glyd (engine linked), glyd-engine -> glyd, glyd-store, LICENSE, NOTICE, LICENSE-engine, NOTICE-engine
# (NOTICE, the credits of others' work, only from a release whose tarballs hold it: the earlier ones do not)
#
#   GLYD_VERSION      the release (e.g. 0.37.0)
#   GLYD_RELEASE_URL  where its files are (default: the GitHub release of the tag; file:///DIR, a folder: the release pipeline's rehearsal, docker/check.sh)
#   GLYD_VERIFY_IDENTITY_PREFIX  the signer, up to the workflow file's name (default: this repository's .github/workflows/)
#   GLYD_VERIFY_REF   the ref the release workflow ran for (default: refs/tags/vVERSION; a rehearsal's branch, refs/heads/NAME)
#   GLYD_OUT          where to lay the files out (default: /out)
set -eu

: "${GLYD_VERSION:?GLYD_VERSION is not set}"
REPO=https://github.com/surya-koritala/Glyd
url=${GLYD_RELEASE_URL:-$REPO/releases/download/v$GLYD_VERSION}
signer=${GLYD_VERIFY_IDENTITY_PREFIX:-$REPO/.github/workflows/}
ref=${GLYD_VERIFY_REF:-refs/tags/v$GLYD_VERSION}
out=${GLYD_OUT:-/out}
COSIGN_VERSION=v3.1.4  # (as scripts/install.sh pins, with the same sha256 of each platform's binary)
die() { printf 'glyd image: %s\n' "$*" >&2; exit 1; }
case "$url" in file://*) proto='=https,file' ;; *) proto='=https' ;; esac
get() { curl --proto "$proto" --tlsv1.2 -fsSL --retry 3 --retry-delay 2 -o "$2" "$1" || die "could not download $1"; }

case "$(uname -m)" in
  x86_64) plat=linux-x86_64; cp=linux-amd64; cosign_sha=424e2c97d0b45fd7a6b608a87f090f35633f4c23ece5f092d48bba11aaf4bbfa ;;
  aarch64 | arm64) plat=linux-aarch64; cp=linux-arm64; cosign_sha=ade83b7aac62e131cacfe96d958948b2150cc9efec46a570a2649b8e27dedad2 ;;
  *) die "there is no Linux release of Glyd for $(uname -m)" ;;
esac

w=$(mktemp -d)
get "https://github.com/sigstore/cosign/releases/download/$COSIGN_VERSION/cosign-$cp" "$w/cosign"
echo "$cosign_sha  $w/cosign" | sha256sum -c - > /dev/null || die "cosign $COSIGN_VERSION is not the file whose sha256 is pinned here"
chmod +x "$w/cosign"

# $1: the list, $2: the workflow that signs it
signed_list() {
  get "$url/$1" "$w/$1"
  get "$url/$1.sigstore.json" "$w/$1.sigstore.json"
  "$w/cosign" verify-blob --bundle "$w/$1.sigstore.json" \
    --certificate-identity "$signer$2@$ref" \
    --certificate-oidc-issuer https://token.actions.githubusercontent.com "$w/$1" \
    || die "$1 of release $GLYD_VERSION is not signed by $signer$2 at $ref"
  echo "$1: signed by $2 at $ref"
}

# $1: the list, $2: the tarball. Downloaded, checked against the list's line for it, unpacked into $w.
listed_tarball() {
  line=$(grep -E "^[0-9a-f]{64}  $2\$" "$w/$1") || die "$1 does not list $2"
  get "$url/$2" "$w/$2"
  (cd "$w" && echo "$line" | sha256sum -c -) || die "$2 is not the file $1 lists"
  tar -xzf "$w/$2" -C "$w"
}

signed_list SHA256SUMS release.yml
signed_list SHA256SUMS-engine release-gpu.yml
cli=glyd-v$GLYD_VERSION-$plat
eng=glyd-engine-v$GLYD_VERSION-$plat
listed_tarball SHA256SUMS "$cli.tar.gz"
listed_tarball SHA256SUMS-engine "$eng.tar.gz"

mkdir -p "$out/cpu" "$out/gpu"
cp "$w/$cli/glyd" "$w/$cli/glyd-store" "$w/$cli/LICENSE" "$out/cpu/"
cp "$w/$eng/glyd" "$w/$cli/glyd-store" "$w/$cli/LICENSE" "$out/gpu/"
cp "$w/$eng/LICENSE" "$out/gpu/LICENSE-engine"
if [ -f "$w/$cli/NOTICE" ]; then cp "$w/$cli/NOTICE" "$out/cpu/"; cp "$w/$cli/NOTICE" "$out/gpu/"; fi
if [ -f "$w/$eng/NOTICE" ]; then cp "$w/$eng/NOTICE" "$out/gpu/NOTICE-engine"; fi
ln -s glyd "$out/gpu/glyd-engine"
chmod 755 "$out/cpu/glyd" "$out/cpu/glyd-store" "$out/gpu/glyd" "$out/gpu/glyd-store"
rm -rf "$w"
"$out/cpu/glyd" --version | head -n 1
"$out/gpu/glyd" --version | head -n 2
