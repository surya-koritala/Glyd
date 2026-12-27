#!/usr/bin/env bash
# AMD's HIP runtime as a file of the release, for a computer with an AMD GPU and no ROCm (glyd-engine/src/amd.rs brings it, with no administrator rights):
#   docker run --rm -v "$PWD:/glyd" -w /glyd rockylinux:8 bash scripts/hip_runtime.sh OUT
# OUT/hip-runtime-VERSION.tar.gz has libamdhip64 and what it opens, from AMD's own packages for Enterprise Linux 8 (glibc 2.28, as the engine's: every newer Linux loads them),
# their signatures checked with AMD's key, whose sha256 is written here; the few libraries of the system they need, which a server may lack; and every licence. The build is given it
# as GLYD_HIP_RUNTIME. OUT/hip-runtime-VERSION-sources.tar.gz has the sources of the two libraries under the LGPL, which are to be had where the libraries are, and libdrm's.
set -euo pipefail
version=7.2.1
key=2de99e2354646a90d9903e2a669fc4e36b02c1bbff7075c481e12d7edab2c88b
[ $# = 1 ] && [ -r /etc/redhat-release ] || { echo "usage, in Enterprise Linux 8's container: bash scripts/hip_runtime.sh OUT" >&2; exit 2; }
mkdir -p "$1"
out=$(cd "$1" && pwd)
w=$(mktemp -d)
trap 'rm -rf "$w" /etc/yum.repos.d/rocm.repo' EXIT

curl --proto '=https' --tlsv1.2 -fsSL --retry 3 https://repo.radeon.com/rocm/rocm.gpg.key -o "$w/key"
echo "$key  $w/key" | sha256sum --check
rpm --import "$w/key"
cat > /etc/yum.repos.d/rocm.repo <<R
[rocm]
name=ROCm $version
baseurl=https://repo.radeon.com/rocm/rhel8/$version/main
gpgcheck=1
gpgkey=file://$w/key
R
dnf install -y -q --setopt=install_weak_deps=False 'dnf-command(download)' binutils hip-runtime-amd numactl-libs elfutils-libelf libdrm zlib libzstd xz-libs bzip2-libs cpio xz > /dev/null

# (a library's name as the others ask for it: its SONAME; the files are the libraries themselves, no links)
mkdir "$w/x"
for f in /opt/rocm-*/lib/{libamdhip64.so.7,libhsa-runtime64.so.1,libamd_comgr.so.3,librocprofiler-register.so.0} \
         /usr/lib64/{libdrm.so.2,libdrm_amdgpu.so.1,libnuma.so.1,libelf.so.1,libz.so.1,libzstd.so.1,liblzma.so.5,libbz2.so.1}; do
    cp -L "$f" "$w/x/$(basename "$f")"
done
chmod 755 "$w"/x/*

# every library they need is among them or the C and C++ ones every Linux has, and none asks for a newer one than glibc 2.28's and GCC 8's
cd "$w/x"
bad=
for f in *; do
    for n in $(readelf -d "$f" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'); do
        case $n in
            libc.so.6 | libm.so.6 | libdl.so.2 | librt.so.1 | libpthread.so.0 | ld-linux-x86-64.so.2 | libstdc++.so.6 | libgcc_s.so.1) ;;
            *) [ -e "$n" ] || { echo "$f needs $n, which is not in the bundle" >&2; bad=1; } ;;
        esac
    done
    for of in GLIBC:2.28 GLIBCXX:3.4.25; do
        most=$( (objdump -T "$f" | grep -oE "\(?${of%:*}_[0-9.]+" | sed 's/.*_//' || true) | sort -uV | tail -n 1)
        [ "$(printf '%s\n' "${most:-0}" "${of#*:}" | sort -V | tail -n 1)" = "${of#*:}" ] || { echo "$f needs ${of%:*} $most, past ${of#*:}" >&2; bad=1; }
    done
done
[ -z "$bad" ] || exit 1
# (AMD's find each other beside themselves; the system's are asked for by them)
for f in libamdhip64.so.7 libhsa-runtime64.so.1 libamd_comgr.so.3; do
    readelf -d "$f" | grep -q 'R.*PATH.*\$ORIGIN' || { echo "$f does not look beside itself" >&2; exit 1; }
done

# the two sources, with libdrm's, and the licence texts that numactl's and libdrm's packages of libraries are without
mkdir "$w/src" "$w/numactl-libs" "$w/libdrm"
cd "$w/src"
dnf download -q --source numactl-libs elfutils-libelf libdrm
# (dnf checks the signature of what it installs, not of what it downloads)
rpm --import /etc/pki/rpm-gpg/RPM-GPG-KEY-rockyofficial
for p in numactl elfutils libdrm; do
    [ "$(ls "$p"-*.src.rpm | wc -l)" = 1 ] || { echo "not one source of $p" >&2; exit 1; }
    rpmkeys --checksig "$p"-*.src.rpm | grep -q ': digests signatures OK$' || { echo "the source of $p is not signed by Rocky Linux" >&2; exit 1; }
done
cd "$w/numactl-libs"
rpm2cpio "$w"/src/numactl-*.src.rpm | cpio -id --quiet --no-absolute-filenames
tar -xf numactl-*.tar.gz --wildcards --strip-components=1 '*/LICENSE.LGPL2.1'
# (libdrm's stands at the head of its files alone)
cd "$w/libdrm"
rpm2cpio "$w"/src/libdrm-*.src.rpm | cpio -id --quiet --no-absolute-filenames
tar -xf libdrm-*.tar.* --wildcards --strip-components=1 '*/xf86drm.c' '*/amdgpu/amdgpu_device.c'
for f in xf86drm.c amdgpu/amdgpu_device.c; do sed '/^#/,$d' "$f"; done > LICENSE
grep -q 'Permission is hereby granted' LICENSE
cd "$w/x"

{
    echo "AMD's HIP runtime (ROCm $version) and the libraries it needs, unchanged, from AMD's packages and Rocky Linux 8's:"
    echo
    rpm -qf --qf '%{NAME} %{VERSION}-%{RELEASE}: %{LICENSE}\n' /opt/rocm-*/lib/{libamdhip64.so.7,libhsa-runtime64.so.1,libamd_comgr.so.3,librocprofiler-register.so.0} \
        /usr/lib64/{libdrm.so.2,libnuma.so.1,libelf.so.1,libz.so.1,libzstd.so.1,liblzma.so.5,libbz2.so.1} | sort -u
    echo
    echo "Glyd opens libamdhip64.so.7 at run time and links none of them. Any of these files may be replaced by another build of the same library. The sources of libnuma and"
    echo "libelf (GNU Lesser General Public License), and libdrm's, are a file of the same release: glyd-hip-runtime-...-sources.tar.gz. The others' are at github.com/ROCm, zlib.net,"
    echo "github.com/facebook/zstd, tukaani.org/xz and sourceware.org/bzip2."
    for p in hip-runtime-amd hsa-rocr comgr rocprofiler-register libdrm numactl-libs elfutils-libelf zlib libzstd xz-libs bzip2-libs; do
        texts=$( (rpm -qL "$p"; rpm -ql "$p" | grep -iE '/(licen[cs]e|copying|copyright)[^/]*$' || true) | sort -u)
        [ ! -d "$w/$p" ] || texts=$(ls -d "$w/$p"/LICENSE*)
        for t in $texts; do
            [ -s "$t" ] || continue
            printf '\n======== %s: %s ========\n\n' "$p" "$(basename "$t")"
            cat "$t"
        done
    done
} > LICENSES.txt
for p in hip hsa comgr rocprofiler libdrm numactl elfutils zlib libzstd xz bzip2; do
    grep -qE "^======== $p" LICENSES.txt || { echo "no licence text of $p" >&2; exit 1; }
done

name=hip-runtime-$version
tar --format=ustar --sort=name --owner=0 --group=0 --mtime=@0 -cf - -- * | gzip -9n > "$out/$name.tar.gz"
cd "$w/src"
tar --format=ustar --sort=name --owner=0 --group=0 --mtime=@0 -czf "$out/$name-sources.tar.gz" -- *
ls -l "$w/x"
ls -l "$out"
