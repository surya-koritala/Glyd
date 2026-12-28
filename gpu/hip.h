// AMD GPUs through HIP: the CUDA names the engine's kernels (glyd-engine/kernels/engine.cu, build.rs with GLYD_HIP=1) and this library
// (glyd_gpu.cu, build_lib_hip.sh) use, as HIP's, included in place of CUDA's headers when the compiler is HIP's (hipcc, or clang -x hip).
// The kernels are written for 32-lane warps (lane = threadIdx.x & 31, masks of 32 bits, shuffles over 32 lanes): RDNA 2, 3 and 4 (gfx10.3,
// gfx11, gfx12) run them as wave32, which the builds pin (-mno-wavefrontsize64); CDNA 3 and 4 (gfx942, gfx950), whose waves have 64 lanes, as two warps a
// wave (below); any other target is refused here, and a device whose waves are neither by the engine (vendor/rocm.rs). Inline PTX has its AMD form
// beside it (#if defined(__HIP_PLATFORM_AMD__)).
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX10__) || defined(__GFX11__) || defined(__GFX12__)
#elif defined(__gfx942__) || defined(__gfx950__)
#define GLYD_WAVE64 1
#else
#error "the AMD build is for RDNA 2, 3 and 4 (gfx10.3, gfx11, gfx12) and CDNA 3 and 4 (gfx942, gfx950) alone"
#endif
#endif

typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;

__device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ __nv_bfloat162 __floats2bfloat162_rn(float lo, float hi) { return __float22bfloat162_rn(make_float2(lo, hi)); }

// A sum, a difference, a product and a quotient rounded by themselves, as CUDA's of these names are. HIP's headers have plain operators under the names, and the
// compiler makes one fused operation, rounded once, of a product and the sum it goes into: a draw's weights (engine.cu) were then not the host's to the bit.
#define GLYD_ROUNDED(NAME, OP)                                               \
    __device__ __forceinline__ float glyd_##NAME(float a, float b) {         \
        _Pragma("clang fp contract(off)") const float r = a OP b;            \
        return r;                                                            \
    }
GLYD_ROUNDED(fadd_rn, +)
GLYD_ROUNDED(fsub_rn, -)
GLYD_ROUNDED(fmul_rn, *)
GLYD_ROUNDED(fdiv_rn, /)
#undef GLYD_ROUNDED
#define __fadd_rn glyd_fadd_rn
#define __fsub_rn glyd_fsub_rn
#define __fmul_rn glyd_fmul_rn
#define __fdiv_rn glyd_fdiv_rn

#if defined(GLYD_WAVE64)
// A wave of 64 lanes is two warps of the kernels': threads 64 w to 64 w + 31 and the 32 after them. A shuffle stays in its own half (HIP's `width`, as CUDA's), a
// vote is its half's word of the wave's, a reduction five exchanges in the half. The two run in step, one branch at a time where they part, so a warp never
// waits in a loop for the other of its wave: the kernels whose warps have parts of their own (producers and consumers) give them out in twos.
template <class T> __device__ __forceinline__ T glyd_shfl(T v, int lane, int width = 32) { return __shfl(v, lane, width); }
#define __shfl_sync(mask, ...) glyd_shfl(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...) __shfl_xor(__VA_ARGS__, 32)
#define __shfl_up_sync(mask, ...) __shfl_up(__VA_ARGS__, 32)
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__, 32)
__device__ __forceinline__ unsigned glyd_ballot(bool p) { return (unsigned)(__ballot(p) >> (__lane_id() & 32u)); }
#define __ballot_sync(mask, p) glyd_ballot((p) != 0)
#define __any_sync(mask, p) (glyd_ballot((p) != 0) != 0u)
#define __all_sync(mask, p) (glyd_ballot((p) == 0) == 0u)
#define __syncwarp(...) __syncwarp()
#define GLYD_REDUCE(NAME, OP)                                                             \
    template <class T> __device__ __forceinline__ T glyd_reduce_##NAME(T v) {             \
        for (int o = 16; o > 0; o >>= 1) {                                                \
            const T w = __shfl_xor(v, o, 32);                                             \
            v = OP;                                                                       \
        }                                                                                 \
        return v;                                                                         \
    }
GLYD_REDUCE(add, v + w)
GLYD_REDUCE(max, v > w ? v : w)
GLYD_REDUCE(min, v < w ? v : w)
#undef GLYD_REDUCE
#define __reduce_add_sync(mask, v) glyd_reduce_add(v)
#define __reduce_max_sync(mask, v) glyd_reduce_max(v)
#define __reduce_min_sync(mask, v) glyd_reduce_min(v)
// (the lanes of the warp that hold this one's value: a value a turn, its first lane's)
template <class T> __device__ __forceinline__ unsigned glyd_match_any(T v) {
    unsigned left = glyd_ballot(true), mine = 0;
    while (left) {
        const bool same = __shfl(v, __builtin_ctz(left), 32) == v;
        const unsigned m = glyd_ballot(same);
        if (same) mine = m;
        left &= ~m;
    }
    return mine;
}
#define __match_any_sync(mask, v) glyd_match_any(v)
#define GLYD_LANE() ((int)(__lane_id() & 31u))
#define GLYD_SHFL(v, lane) __shfl(v, lane, 32)
#else
// The warp functions with a mask: one wave is the warp, every lane in it (HIP's own take 64-bit masks)
#define __shfl_sync(mask, ...) __shfl(__VA_ARGS__)
#define __shfl_xor_sync(mask, ...) __shfl_xor(__VA_ARGS__)
#define __shfl_up_sync(mask, ...) __shfl_up(__VA_ARGS__)
#define __shfl_down_sync(mask, ...) __shfl_down(__VA_ARGS__)
#define __ballot_sync(mask, p) ((unsigned)__ballot(p))
#define __any_sync(mask, p) __any(p)
#define __all_sync(mask, p) __all(p)
#define __syncwarp(...) __syncwarp()
#define __reduce_add_sync(mask, v) __reduce_add_sync((unsigned long long)(mask), v)
#define __reduce_max_sync(mask, v) __reduce_max_sync((unsigned long long)(mask), v)
#define __reduce_min_sync(mask, v) __reduce_min_sync((unsigned long long)(mask), v)
#define __match_any_sync(mask, v) ((unsigned)__match_any_sync((unsigned long long)(mask), v))
#define GLYD_LANE() ((int)__lane_id())
#define GLYD_SHFL(v, lane) __shfl(v, lane)
#endif

// CUDA's named barriers (bar.sync, bar.arrive), which AMD's GPUs have not: a count a barrier of the warps that have come, in shared memory. The one that waits
// sleeps until its own turn's are all there; a block's waves are resident together, so the others go on meanwhile. The counts only grow, so a turn ends once.
// A kernel that uses them calls glyd_bar_init first, every thread of the block.
constexpr int GLYD_BARS = 16;
__device__ __forceinline__ uint32_t* glyd_bars() {
    __shared__ uint32_t come[GLYD_BARS];
    return come;
}
__device__ __forceinline__ void glyd_bar_init() {
    if (threadIdx.x < GLYD_BARS) glyd_bars()[threadIdx.x] = 0;
    __syncthreads();
}
__device__ __forceinline__ uint32_t glyd_bar_come(int id) {
    uint32_t before = 0;
    __syncwarp();
    if (GLYD_LANE() == 0) before = __hip_atomic_fetch_add(glyd_bars() + id, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
    return before;
}
__device__ __forceinline__ void glyd_bar_sync(int id, uint32_t warps) {
    const uint32_t all = (GLYD_SHFL(glyd_bar_come(id), 0) / warps + 1) * warps;
    while ((int32_t)(__hip_atomic_load(glyd_bars() + id, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) - all) < 0) __builtin_amdgcn_s_sleep(1);
}

// The cache-hinted loads as plain ones (and the read-only load of a bf16, which HIP's __ldg does not take)
#define __ldcs(p) (*(p))
#define __ldcg(p) (*(p))
__device__ __forceinline__ __nv_bfloat16 __ldg(const __nv_bfloat16* p) { return *p; }

#define __trap() __builtin_trap()

// The four-byte dot products (CUDA's __dp4a): the sum of the bytes' products, plus c
__device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
#pragma unroll
    for (int i = 0; i < 32; i += 8) c += ((a >> i) & 0xFFu) * ((b >> i) & 0xFFu);
    return c;
}
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#pragma unroll
    for (int i = 0; i < 32; i += 8) c += (int)(signed char)(a >> i) * (int)(signed char)(b >> i);
    return c;
}

// Shared memory by its 32-bit address (CUDA's shared window; AMD's LDS, address space 3)
#define GLYD_LDS(T, a) (*(__attribute__((address_space(3))) T*)(uintptr_t)(uint32_t)(a))
__device__ __forceinline__ uint32_t glyd_lds_addr(const void* p) { return (uint32_t)(uintptr_t)(const __attribute__((address_space(3))) void*)p; }
#define __cvta_generic_to_shared(p) ((size_t)glyd_lds_addr(p))
// 16 bytes into shared memory at its 32-bit address (one ds_write_b128; HIP's uint4 cannot be assigned in address space 3)
__device__ __forceinline__ void glyd_lds_put16(uint32_t a, uint4 v) {
    typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
    GLYD_LDS(u32x4, a) = u32x4{v.x, v.y, v.z, v.w};
}

// The tensor cores' warp operations (mma.sync, ldmatrix, movmatrix) as shuffles and FMAs
#include "warp_emu.h"

// Hopper's kernel parameters (TMA's tensor maps), for the declarations of its kernels alone: on AMD their bodies trap and the host never
// launches them (glyd_gpu.cu)
#define __grid_constant__
struct CUtensorMap {
    alignas(64) unsigned long long opaque[16];
};

// The CUDA runtime's names the library's host code uses
typedef hipError_t cudaError_t;
typedef hipStream_t cudaStream_t;
typedef hipEvent_t cudaEvent_t;
typedef hipDeviceProp_t cudaDeviceProp;
typedef hipDeviceAttribute_t cudaDeviceAttr;
typedef hipFuncAttributes cudaFuncAttributes;
typedef hipStreamCaptureStatus cudaStreamCaptureStatus;
#define CUDART_VERSION HIP_VERSION
#define cudaSuccess hipSuccess
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorNotSupported hipErrorNotSupported
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorLaunchFailure hipErrorLaunchFailure
#define cudaErrorIllegalState hipErrorIllegalState
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
template <class F>
static inline hipError_t cudaFuncSetAttribute(F f, hipFuncAttribute a, int v) {
    return hipFuncSetAttribute((const void*)f, a, v);
}
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutMaxShared 100
#define cudaFuncGetAttributes hipFuncGetAttributes
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventRecord hipEventRecord
#define cudaEventDestroy hipEventDestroy
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
