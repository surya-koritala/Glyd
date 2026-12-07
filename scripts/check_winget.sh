#!/bin/sh
# Checks the winget manifests of a release (scripts/winget_manifest.sh makes them; winget/ keeps the release's own):
#   sh scripts/check_winget.sh VERSION [DIR]
# DIR (default: winget) holds manifests/g/Glyd/Glyd/VERSION/, the layout of microsoft/winget-pkgs. What is checked: the three files are there (the version, the
# installer and the en-US locale); each says this package, this version, its own manifest type and the one manifest version, and its first lines name the schema of
# that type; the installer's address is the release's zip, the file it starts is the zip's glyd.exe, and its sha256 is the line of the release's SHA256SUMS-engine for
# that zip (the list is read again here, not taken from the script that made the manifests). winget's schemas (aka.ms/winget-manifest.*.schema.json) are not in this
# repository, so the files are not validated against them; the signature of the list is checked by winget_manifest.sh where cosign is on the PATH, not here.
#   GLYD_RELEASE_URL  where the release's files are (https://... or file:///DIR; default: the GitHub release v<VERSION>)
# Every difference is said; the exit status is 1 if there was one.
set -eu
v=${1:?usage: sh scripts/check_winget.sh VERSION [DIR]}
v=${v#v}
dir=${2:-winget}/manifests/g/Glyd/Glyd/$v
REPO=https://github.com/surya-koritala/Glyd
url=${GLYD_RELEASE_URL:-$REPO/releases/download/v$v}
id=Glyd.Glyd
schema=1.10.0
zip=glyd-engine-v$v-windows-x86_64.zip
bad=0
fail() { printf 'winget check: %s\n' "$*" >&2; bad=1; }
# the file $1 has the line $2, whole
has() { grep -Fxq -- "$2" "$dir/$1" || fail "$1 does not say: $2"; }

version_file=$id.yaml
installer_file=$id.installer.yaml
locale_file=$id.locale.en-US.yaml
for f in "$version_file" "$installer_file" "$locale_file"; do
  [ -f "$dir/$f" ] || fail "$dir/$f is missing"
done
[ "$bad" = 0 ] || exit 1

for f in "$version_file" "$installer_file" "$locale_file"; do
  has "$f" "PackageIdentifier: $id"
  has "$f" "PackageVersion: $v"
  has "$f" "ManifestVersion: $schema"
done
has "$version_file" "ManifestType: version"
has "$installer_file" "ManifestType: installer"
has "$locale_file" "ManifestType: defaultLocale"
# (the schema each file names on its second line is the schema of its own type and of the manifest version)
for pair in "$version_file:version" "$installer_file:installer" "$locale_file:defaultLocale"; do
  # shellcheck disable=SC2016 # (the $schema key is the text winget's files carry)
  want=$(printf '# yaml-language-server: $schema=https://aka.ms/winget-manifest.%s.%s.schema.json' "${pair#*:}" "$schema")
  [ "$(sed -n 2p "$dir/${pair%%:*}")" = "$want" ] || fail "${pair%%:*} does not name the schema on its second line: $want"
done
has "$version_file" "DefaultLocale: en-US"
has "$locale_file" "PackageLocale: en-US"

# the installer: the release's zip, started at its glyd.exe, with the sha256 the release lists
has "$installer_file" "    InstallerUrl: $REPO/releases/download/v$v/$zip"
has "$installer_file" "  - RelativeFilePath: glyd-engine-v$v-windows-x86_64\\glyd.exe"
[ "$(grep -c '^ *InstallerSha256:' "$dir/$installer_file")" = 1 ] || fail "$installer_file has not exactly one InstallerSha256"
got=$(sed -n 's/^ *InstallerSha256: *//p' "$dir/$installer_file" | tr 'A-F' 'a-f')
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
curl --proto '=https,file' --tlsv1.2 -fsSL --retry 3 -o "$tmp/SHA256SUMS-engine" "$url/SHA256SUMS-engine" || { fail "could not download $url/SHA256SUMS-engine"; exit 1; }
want=$(awk -v f="$zip" '$2 == f { print $1 }' "$tmp/SHA256SUMS-engine" | tr 'A-F' 'a-f')
printf '%s' "$want" | grep -qE '^[0-9a-f]{64}$' || { fail "SHA256SUMS-engine of v$v does not list $zip"; exit 1; }
[ "$got" = "$want" ] || fail "the installer's InstallerSha256 is ${got:-none}, and SHA256SUMS-engine of v$v lists $want for $zip"

[ "$bad" = 0 ] || exit 1
echo "winget check: the manifests of $id $v in $dir are ok (three files, schema $schema, $zip sha256 $want as the release lists it)"
