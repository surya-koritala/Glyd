#!/usr/bin/env bash
# The engine's table of HIP's runtime (glyd-engine/src/vendor/rocm.rs) against AMD's own runtime and headers, with no AMD GPU: every function the engine asks for by
# name is one libamdhip64 has, and every number it passes is the one HIP's header gives that name. ROCM_PATH: where ROCm is (/opt/rocm).
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
rocm=${ROCM_PATH:-/opt/rocm}
table=$here/glyd-engine/src/vendor/rocm.rs
lib=$(ls "$rocm"/lib/libamdhip64.so.[0-9] | sort -V | tail -1)
grep -q "\"$(basename "$lib")\"" "$table" || { echo "the engine does not open $(basename "$lib"), which this ROCm has: LIBS in $table" >&2; exit 1; }

names=$(sed -n 's/^    ("cu[A-Za-z0-9_]*", "\(hip[A-Za-z0-9]*\)"),$/\1/p' "$table"; printf '%s\n' hipDeviceGetAttribute hipGetDeviceCount hipDeviceGet)
has=$(nm -D --defined-only "$lib" | awk '{ sub(/@.*/, "", $3); print $3 }' | sort -u)
missing=$(comm -23 <(sort -u <<< "$names") - <<< "$has")
[ -z "$missing" ] || { echo "$(basename "$lib") has no function of these names:" $missing >&2; exit 1; }

# (the numbers as the engine writes them: device.rs's Attr and rocm.rs's match for the attributes, the flags at their calls)
number() { sed -n "s/^        $1 => \([0-9]*\),\$/\1/p" "$table"; }
p2p=$(sed -n 's/^pub const P2P_ATOMICS: c_int = \([0-9]*\);$/\1/p' "$table")
g++ -std=c++17 -fsyntax-only -D__HIP_PLATFORM_AMD__ -I"$rocm/include" -x c++ - << CPP
#include <hip/hip_runtime_api.h>
static_assert(hipDeviceAttributeComputeCapabilityMajor == $(number 75), "the compute capability");
static_assert(hipDeviceAttributeComputeCapabilityMinor == $(number 76), "the compute capability's second part");
static_assert(hipDeviceAttributeMultiprocessorCount == $(number 16), "the multiprocessors");
static_assert(hipDeviceAttributeWarpSize == $(number 10), "the warp size");
static_assert(hipDeviceAttributeIntegrated == $(number 18), "a GPU that shares the computer's memory");
static_assert(hipDevP2PAttrNativeAtomicSupported == $p2p, "atomic operations between GPUs");
static_assert(hipStreamNonBlocking == 1 && hipStreamCaptureModeRelaxed == 2, "a stream and its capture");
static_assert(hipHostMallocPortable == 1 && hipHostMallocMapped == 2, "pinned memory");
static_assert(hipHostRegisterPortable == 1 && hipHostRegisterMapped == 2, "memory pinned where it is");
static_assert(hipEventDisableTiming == 2 && hipEventRecordExternal == 1, "events");
static_assert(hipErrorNotReady == 600 && hipErrorOutOfMemory == 2 && hipErrorNoDevice == 100, "the errors the engine knows");
CPP
echo "$(basename "$lib"): $(wc -w <<< "$names") functions and the numbers of HIP's header are the engine's"

# (RCCL, which `--collectives nccl` opens, where this ROCm has it: NCCL's names, and its numbers for bytes and a communicator's id)
rccl=$(ls "$rocm"/lib/librccl.so.[0-9] 2> /dev/null | tail -1 || true)
if [ -n "$rccl" ]; then
    grep -q "\"$(basename "$rccl")\"" "$table" || { echo "the engine does not open $(basename "$rccl"), which this ROCm has: NCCL in $table" >&2; exit 1; }
    names=$(sed -n 's/^        fn \(nccl[A-Za-z]*\)(.*$/\1/p' "$here/glyd-engine/src/ffi.rs" | sort -u)
    has=$(nm -D --defined-only "$rccl" | awk '{ sub(/@.*/, "", $3); print $3 }' | sort -u)
    missing=$(comm -23 - <(echo "$has") <<< "$names")
    [ -n "$names" ] && [ -z "$missing" ] || { echo "$(basename "$rccl") has no function of these names:" $missing >&2; exit 1; }
    [ ! -f "$rocm/include/rccl/rccl.h" ] || g++ -std=c++17 -fsyntax-only -D__HIP_PLATFORM_AMD__ -I"$rocm/include" -x c++ - << 'CPP'
#include <rccl/rccl.h>
static_assert(ncclUint8 == 1 && sizeof(ncclUniqueId) == 128 && ncclSuccess == 0, "bytes, a communicator's id and success");
CPP
    echo "$(basename "$rccl"): $(wc -w <<< "$names") functions are the engine's"
fi
