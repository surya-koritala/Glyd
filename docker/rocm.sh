#!/usr/bin/env bash
# Installs packages of AMD's ROCm 7.2.1 on Ubuntu 24.04 (x86_64), from AMD's own repository, its key checked against the sha256 written here:
#   bash docker/rocm.sh PACKAGE...        (as root: hip-runtime-amd for the image, hip-dev and rocm-device-libs for the kernels' compiler)
# /opt/rocm is the folder, and its libraries are where the system's loader looks.
set -euo pipefail
version=7.2.1
key=2de99e2354646a90d9903e2a669fc4e36b02c1bbff7075c481e12d7edab2c88b
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends ca-certificates curl gpg > /dev/null
w=$(mktemp -d)
curl --proto '=https' --tlsv1.2 -fsSL --retry 3 https://repo.radeon.com/rocm/rocm.gpg.key -o "$w/key"
echo "$key  $w/key" | sha256sum --check
mkdir -p /etc/apt/keyrings
gpg --dearmor < "$w/key" > /etc/apt/keyrings/rocm.gpg
rm -rf "$w"
echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/$version noble main" > /etc/apt/sources.list.d/rocm.list
# (Ubuntu has a hipcc of its own with a higher version number, 5.7: ROCm's packages are preferred)
printf 'Package: *\nPin: origin repo.radeon.com\nPin-Priority: 1001\n' > /etc/apt/preferences.d/rocm-pin
apt-get update -qq
apt-get install -y -qq --no-install-recommends "$@" > /dev/null
[ -e /opt/rocm ] || ln -s "$(ls -d /opt/rocm-*/ | head -n 1)" /opt/rocm
echo /opt/rocm/lib > /etc/ld.so.conf.d/glyd-rocm.conf
ldconfig
