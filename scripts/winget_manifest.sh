#!/bin/sh
# The winget manifests (version, installer, en-US locale; schema 1.10.0) of a release's Windows zip, from the release's own files:
#   sh scripts/winget_manifest.sh VERSION [OUT]
# writes OUT/manifests/g/Glyd/Glyd/VERSION/ (OUT default: winget), the layout of microsoft/winget-pkgs, so the folder is what a submission adds there.
# The zip's sha256 is the line of the release's SHA256SUMS-engine for glyd-engine-vVERSION-windows-x86_64.zip; where cosign is on the PATH, that list's
# signature is checked first (signed by release-gpu.yml at the tag), as install.sh checks a tarball's.
#   GLYD_RELEASE_URL  where the release's files are (https://... or file:///DIR; default: the GitHub release v<VERSION>)
#   GLYD_VERIFY_IDENTITY  who signed the list, in place of release-gpu.yml at the tag (the release pipeline's rehearsal: that workflow at a branch)
set -eu
v=${1:?usage: sh scripts/winget_manifest.sh VERSION [OUT]}
v=${v#v}
out=${2:-winget}
REPO=https://github.com/surya-koritala/Glyd
url=${GLYD_RELEASE_URL:-$REPO/releases/download/v$v}
id=Glyd.Glyd
schema=1.10.0
zip=glyd-engine-v$v-windows-x86_64.zip
die() { printf 'winget manifest: %s\n' "$*" >&2; exit 1; }
get() { curl --proto '=https,file' --tlsv1.2 -fsSL --retry 3 -o "$2" "$1" || die "could not download $1"; }

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
get "$url/SHA256SUMS-engine" "$tmp/SHA256SUMS-engine"
if command -v cosign > /dev/null 2>&1; then
  get "$url/SHA256SUMS-engine.sigstore.json" "$tmp/SHA256SUMS-engine.sigstore.json"
  cosign verify-blob --bundle "$tmp/SHA256SUMS-engine.sigstore.json" \
    --certificate-identity "${GLYD_VERIFY_IDENTITY:-$REPO/.github/workflows/release-gpu.yml@refs/tags/v$v}" \
    --certificate-oidc-issuer https://token.actions.githubusercontent.com "$tmp/SHA256SUMS-engine" > /dev/null 2>&1 \
    || die "SHA256SUMS-engine of v$v is not signed by ${GLYD_VERIFY_IDENTITY:-release-gpu.yml at v$v}"
  echo "SHA256SUMS-engine: signature checked"
else
  echo "SHA256SUMS-engine: no cosign on the PATH, so its signature is not checked (the list is read over TLS from $url)"
fi
sha=$(awk -v f="$zip" '$2 == f { print $1 }' "$tmp/SHA256SUMS-engine")
printf '%s' "$sha" | grep -qE '^[0-9a-f]{64}$' || die "SHA256SUMS-engine of v$v does not list $zip"
sha=$(printf '%s' "$sha" | tr 'a-f' 'A-F')

# (the GPUs that release runs on: Turing's from the one after 0.41)
case $v in 0.[0-9].* | 0.[123][0-9].* | 0.40.* | 0.41.*) gpus=Ampere ;; *) gpus=Turing ;; esac

dir=$out/manifests/g/Glyd/Glyd/$v
mkdir -p "$dir"
top() {
  printf '# Made by scripts/winget_manifest.sh from release v%s of %s.\n' "$v" "$REPO"
  # shellcheck disable=SC2016 # (the $schema key is the text winget's files carry)
  printf '# yaml-language-server: $schema=https://aka.ms/winget-manifest.%s.%s.schema.json\n\n' "$1" "$schema"
  printf 'PackageIdentifier: %s\nPackageVersion: %s\n' "$id" "$v"
}

{
  top version
  printf 'DefaultLocale: en-US\nManifestType: version\nManifestVersion: %s\n' "$schema"
} > "$dir/$id.yaml"

{
  top installer
  cat <<EOF
InstallerType: zip
NestedInstallerType: portable
NestedInstallerFiles:
  - RelativeFilePath: glyd-engine-v$v-windows-x86_64\\glyd.exe
    PortableCommandAlias: glyd
Commands:
  - glyd
MinimumOSVersion: 10.0.17763.0
Installers:
  - Architecture: x64
    InstallerUrl: $REPO/releases/download/v$v/$zip
    InstallerSha256: $sha
ManifestType: installer
ManifestVersion: $schema
EOF
} > "$dir/$id.installer.yaml"

{
  top defaultLocale
  cat <<EOF
PackageLocale: en-US
Publisher: Glyd
PublisherUrl: $REPO
PublisherSupportUrl: $REPO/issues
PackageName: Glyd
PackageUrl: https://getglyd.com
License: Apache-2.0
LicenseUrl: $REPO/blob/v$v/LICENSE
ShortDescription: Compressed LLM inference for NVIDIA GPUs, and lossless file compression, in one program.
Description: |-
  glyd runs open large language models on an NVIDIA GPU ($gpus or newer, driver 535 or newer) with their weights compressed, losslessly or at a
  level you choose: glyd run for a chat, glyd serve for an OpenAI-compatible API, glyd doctor to check the machine. It also compresses files.
  The program is not code-signed; the release's files are signed with Sigstore by the workflow that built them.
Moniker: glyd
Tags:
  - llm
  - inference
  - cuda
  - nvidia
  - compression
ReleaseNotesUrl: $REPO/releases/tag/v$v
Documentations:
  - DocumentLabel: Guide
    DocumentUrl: https://surya-koritala.github.io/Glyd/guide/
ManifestType: defaultLocale
ManifestVersion: $schema
EOF
} > "$dir/$id.locale.en-US.yaml"

echo "winget manifests of $id $v in $dir ($zip, sha256 $sha)"
