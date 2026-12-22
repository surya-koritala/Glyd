// NVIDIA Turing (compute capability 7.5: T4, the RTX 20 series): what its machine code has not of Ampere's (8.0), each as the kernels ask for it. It has
// ldmatrix, movmatrix and the tensor cores' fp16 products of eight steps (mma.sync m16n8k8); it has no bf16 products, no bf16 FMA, no asynchronous copy into shared memory
// (cp.async), no reduction over a warp, no conversion of two fp16 at once and no word on what L2 is to keep. The includer has the CUDA headers before it; on any other target this file is empty.
#pragma once
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#define GLYD_TURING 1

__device__ __forceinline__ int glyd_laneid() {
    int l;
    asm("mov.u32 %0, %%laneid;" : "=r"(l));
    return l;
}
#define GLYD_LANE() glyd_laneid()
#define GLYD_SHFL(v, lane) __shfl_sync(0xffffffffu, v, lane)
#define GLYD_LDS(T, a) (*(T*)__cvta_shared_to_generic(a))
#include "warp_emu.h"

// The sum and the largest of a whole warp's values
__device__ __forceinline__ uint32_t __reduce_add_sync(uint32_t mask, uint32_t v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(mask, v, d);
    return v;
}
__device__ __forceinline__ uint32_t __reduce_max_sync(uint32_t mask, uint32_t v) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const uint32_t o = __shfl_xor_sync(mask, v, d);
        v = v > o ? v : o;
    }
    return v;
}

// A line of 128 bytes asked of L2 ahead
__device__ __forceinline__ void glyd_ask_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }

// 16 bytes into shared memory at its 32-bit address, zeros where !ok: the copy is made when it is asked for, so a commit and a wait have nothing to wait for
__device__ __forceinline__ void glyd_cp16(uint32_t dst, const void* src, bool ok) {
    const uint4 v = ok ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

// Two floats as two fp16, rounded to nearest, the first in the low half
__device__ __forceinline__ uint32_t glyd_f16x2(float x, float y) {
    unsigned short lo, hi;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(lo) : "f"(x));
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(hi) : "f"(y));
    return (uint32_t)lo | (uint32_t)hi << 16;
}
// Two bf16 as two fp16: the value itself from 2^-17 to 2^16 (fp16 has 11 bits there, or in its subnormal range the 8 a bf16 has)
__device__ __forceinline__ uint32_t glyd_fp16x2(uint32_t w) { return glyd_f16x2(glyd_bf_lo(w), glyd_bf_hi(w)); }

// c += a (16x16 fp16, row) b (16x8 fp16, col), fp32 sums: its two halves of eight steps, the fragments' first registers and then their last
__device__ __forceinline__ void glyd_mma16816h(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a2), "r"(a3), "r"(b1));
}

// The product by shuffles and FMAs (warp_emu.h), which take a bf16 as it is. A function called and not a copy at every product: few tiles want it, and the
// kernels' products are unrolled by the hundred. (Its values go in and out as values: an array handed over by its address would keep a kernel's sums in memory.)
__device__ __noinline__ float4 glyd_mma_bf16(float4 c, uint4 a, uint2 b) {
    if (!__any_sync(0xffffffffu, ((a.x | a.y | a.z | a.w) & 0x7FFF7FFFu) != 0)) return c;  // (rows of zeros: a tile past a prompt's end)
    float s[4] = {c.x, c.y, c.z, c.w};
    const uint32_t f[4] = {a.x, a.y, a.z, a.w};
    glyd_mma16816(s, f, b.x, b.y);
    return make_float4(s[0], s[1], s[2], s[3]);
}

// c += a (16x16 bf16, row) b (16x8 bf16, col), fp32 sums, where a tile holds values that fp16 does not take as they are (`glyd_mma_fp16`). A sum is of a's row and b's
// column alone, so the row and the column alone say how it is made: a row or a column fp16 does not hold is one with a value of 2^16 or more (past fp16's end), or one
// that is not all zeros and has no value of 2^-16 or more (fp16's steps of 2^-24 would show in it); a sum of one is `glyd_mma_bf16`'s, every other the tensor cores'.
// No row's bits then turn on the rows that share its tile: a sequence says the same whatever runs beside it and wherever its passes were cut.
__device__ __noinline__ float4 glyd_mma_tile(float4 c, uint4 a, uint2 b) {
    constexpr uint32_t MAG = 0x7FFF7FFFu, TOP = 0x80008000u, END = 0x38803880u, SEEN = 0x48804880u;  // (0x8000 less 2^16, 0x4780, and less 2^-16, 0x3780)
    // (a bit for each four lanes: lanes 4 r to 4 r + 3 hold rows r and r + 8 of a, and column r of b)
    const auto held = [](uint32_t m) { return (m | m >> 1 | m >> 2 | m >> 3) & 0x11111111u; };
    const auto bad = [&](uint32_t u, uint32_t v) {
        const uint32_t x = u & MAG, y = v & MAG;
        const uint32_t past = __ballot_sync(0xffffffffu, (((x + END) | (y + END)) & TOP) != 0);
        const uint32_t seen = __ballot_sync(0xffffffffu, (((x + SEEN) | (y + SEEN)) & TOP) != 0);
        const uint32_t some = __ballot_sync(0xffffffffu, (x | y) != 0);
        return held(past) | (held(some) & ~held(seen));
    };
    const uint32_t r0 = bad(a.x, a.z), r8 = bad(a.y, a.w), cs = bad(b.x, b.y);
    float h[4] = {c.x, c.y, c.z, c.w};
    glyd_mma16816h(h, glyd_fp16x2(a.x), glyd_fp16x2(a.y), glyd_fp16x2(a.z), glyd_fp16x2(a.w), glyd_fp16x2(b.x), glyd_fp16x2(b.y));
    if (!(r0 | r8 | cs)) return make_float4(h[0], h[1], h[2], h[3]);
    const float4 f = glyd_mma_bf16(c, a, b);
    const int lane = GLYD_LANE(), row = lane & 28, col = (lane & 3) * 8;  // (the bits of its rows, and of the first of its two columns)
    const bool t0 = r0 >> row & 1, t8 = r8 >> row & 1, c0 = cs >> col & 1, c1 = cs >> (col + 4) & 1;
    return make_float4(t0 | c0 ? f.x : h[0], t0 | c1 ? f.y : h[1], t8 | c0 ? f.z : h[2], t8 | c1 ? f.w : h[3]);
}

// c += a (16x16 bf16, row) b (16x8 bf16, col), fp32 sums: on the tensor cores with the operands as fp16. A tile whose every value is zero or from 2^-16 to 2^16 goes
// straight there; one with any other is `glyd_mma_tile`'s, which makes the same sums of every row and column fp16 holds. There an operand is off by 2^-25 at most, 2^-9
// of the largest beside it in its row; a bf16 itself is a value rounded to 2^-9 of it.
__device__ __forceinline__ void glyd_mma_fp16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    // (a half's magnitude, a bf16's bits without its sign, plus 0x8000 - LIMIT has its top bit set from LIMIT on, and carries into no other half)
    constexpr uint32_t MAG = 0x7FFF7FFFu, TOP = 0x80008000u, END = 0x38803880u, SEEN = 0x48804880u, SOME = 0x7FFF7FFFu;
    const auto odd = [](uint32_t w) {
        const uint32_t m = w & MAG;
        return ((m + SOME) & ~(m + SEEN)) | (m + END);
    };
    if (!__any_sync(0xffffffffu, ((odd(a[0]) | odd(a[1]) | odd(a[2]) | odd(a[3]) | odd(b0) | odd(b1)) & TOP) != 0)) {
        glyd_mma16816h(c, glyd_fp16x2(a[0]), glyd_fp16x2(a[1]), glyd_fp16x2(a[2]), glyd_fp16x2(a[3]), glyd_fp16x2(b0), glyd_fp16x2(b1));
    } else {
        const float4 r = glyd_mma_tile(make_float4(c[0], c[1], c[2], c[3]), make_uint4(a[0], a[1], a[2], a[3]), make_uint2(b0, b1));
        c[0] = r.x, c[1] = r.y, c[2] = r.z, c[3] = r.w;
    }
}
#endif
