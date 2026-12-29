// The products of a release's NVFP4 and MXFP4 matrices held as released (src/fp4_held.rs), by the block-scaled FP4 matrix instruction of NVIDIA's consumer
// Blackwell GPUs: compiled for that family's own target alone (120f), empty for every other one.
//
// The instruction (PTX ISA, "mma", its block-scaled forms; "Block Scaling" and the fragments of m16n8k64 with 4-bit elements) multiplies 16 rows by 8 rows
// over 64 columns, both of E2M1 codes, each run of 16 or 32 columns of a row times that run's scale, and adds in fp32. So a product's input is rounded to
// the weights' form first (`fp4b_round`), in the workspace, and then multiplied (`fp4b_linear`, `fp4b_moe`). The two forms are one source: `F::RUN`.
//
// The forms of the instruction and the two scales' places follow llama.cpp's use of it, ggml/src/ggml-cuda/mma.cuh (MIT licence), and vLLM's NVFP4 kernels'
// rounding of the input, csrc/quantization/fp4 (Apache-2.0); the pack's order, the plan and the sums' order are this engine's.

#if defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300

namespace fp4b {

// A form: the values of a run, the bytes of a step's scales of a row (a step: 64 columns), and the instruction. a: four words of the 16 rows, b: two of the
// 8, sa and sb: their runs' scales, a byte each, from the low one up. The selectors {0, 0}: a's scales from the lanes 4 g (row g) and 4 g + 1 (row g + 8),
// b's from the lane 4 g; of the two-scale form the low half of the word.
struct Nv {
    static constexpr int RUN = 16;
    typedef uint32_t Scales;
    __device__ static __forceinline__ void mma(float* d, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    }
};
struct Mx {
    static constexpr int RUN = 32;
    typedef uint16_t Scales;
    __device__ static __forceinline__ void mma(float* d, const uint4& a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
    }
};

// A pack: its codes, 512 bytes a step of 16 rows by 64 columns (four words a lane), four steps of rows beside each other, then the columns, then the row
// blocks of 64; `blocks`: a row block's two floats (what its sums are times, what its input is times), to a whole 128 bytes, then the scales, a step's rows
// in order (src/fp4_held.rs `code_at`, `scale_at`).
template <class F>
struct Pack {
    const uint4* codes;
    const typename F::Scales* scales;
    const float2* own;
    int64_t KS;  // the steps of a row
    __device__ __forceinline__ Pack(const unsigned char* data, const unsigned char* blocks, int64_t rows, int64_t K)
        : codes((const uint4*)data), scales((const typename F::Scales*)(blocks + (rows / 64 * 8 + 127) / 128 * 128)), own((const float2*)blocks), KS(K / 64) {}
};

// The nearest E2M1 code to v, a tie to the even one, past 6 the largest (src/fp4_held.rs `e2m1_nearest`).
__device__ __forceinline__ uint32_t e2m1(float v) {
    const float a = fabsf(v);
    const float c = a < 2.f ? rintf(2.f * a) : a < 4.f ? 4.f + rintf(a - 2.f) : fminf(6.f + rintf(0.5f * (a - 4.f)), 7.f);
    return (uint32_t)c | (__float_as_uint(v) >> 31) << 3;
}
// The nearest E4M3 byte to v, zero or above, past 448 the largest (`e4m3_nearest`), and a byte's value.
__device__ __forceinline__ uint32_t e4m3(float v) {
    if (v >= 448.f) return 0x7E;
    if (v < 0.015625f) return (uint32_t)rintf(v * 512.f);
    const uint32_t b = __float_as_uint(v);
    return min(((b + 0x7FFFFu + (b >> 20 & 1u)) >> 20) - (120u << 3), 0x7Eu);
}
__device__ __forceinline__ float e4m3_value(uint32_t s) {
    return s < 8 ? (float)s * 0.001953125f : __uint_as_float((s << 20) + (120u << 23));
}

// Rows of x [.., K] rounded to the form, a block a row, a thread a run: the codes [rows, K / 2], two a byte in the columns' order, and the scales
// [rows, K / RUN]. Row i is x's row i times own[0].y; with a plan (`moe_way`'s) it is the i-th pair's of the order: its token's row (gather) or row i, times its expert's.
template <class F>
__device__ __forceinline__ void round(const __nv_bfloat16* x, int64_t K, const unsigned char* blocks, int64_t per, const int* plan, int E, int64_t k, int gather,
                                      unsigned char* codes, unsigned char* scales) {
    const int64_t i = blockIdx.x;
    const float2* own = (const float2*)blocks;
    int64_t row = i;
    float in = __ldg(&own[0].y);
    if (plan) {
        const int hits = __ldg(plan);
        const int *start = plan + 1 + E, *order = plan + 2 + 2 * E;
        if (i >= __ldg(start + hits)) return;  // (a pair routed nowhere)
        int lo = 0, hi = hits;                 // (the last expert whose pairs start at i or before)
        while (hi - lo > 1) {
            const int mid = (lo + hi) / 2;
            if (__ldg(start + mid) <= i) lo = mid;
            else hi = mid;
        }
        in = __ldg(&own[__ldg(plan + 1 + lo) * per].y);
        if (gather) row = __ldg(order + i) / k;
    }
    const __nv_bfloat162* from = (const __nv_bfloat162*)(x + row * K);
    for (int64_t r = threadIdx.x; r < K / F::RUN; r += blockDim.x) {
        float v[F::RUN], most = 0.f;
#pragma unroll
        for (int c = 0; c < F::RUN; c += 2) {
            const float2 p = __bfloat1622float2(from[(r * F::RUN + c) / 2]);
            v[c] = p.x, v[c + 1] = p.y;
            most = fmaxf(most, fmaxf(fabsf(p.x), fabsf(p.y)));
        }
        uint32_t scale;
        float by;
        if constexpr (F::RUN == 16) {
            scale = e4m3(most * in * (1.f / 6.f));
            by = scale ? in / e4m3_value(scale) : 0.f;
        } else {
            const uint32_t e = (__float_as_uint(most) + (1u << 21)) >> 23;
            scale = min(e > 2 ? e - 2 : 0u, 253u);
            by = __uint_as_float((254 - scale) << 23);
        }
        scales[i * (K / F::RUN) + r] = (unsigned char)scale;
        uint32_t* to = (uint32_t*)(codes + i * (K / 2) + r * (F::RUN / 2));
#pragma unroll
        for (int w = 0; w < F::RUN / 8; w++) {
            uint32_t c = 0;
#pragma unroll
            for (int j = 0; j < 8; j++) c |= e2m1(v[8 * w + j] * by) << (4 * j);
            to[w] = c;
        }
    }
}

// A warp's sums of 16 rows of the matrix (row block rb's quarter q) over its steps s0 to s1, with rows `at` to `at + n` of the input rounded, 8 a tile, MT tiles.
template <class F, int MT>
__device__ __forceinline__ void steps(const Pack<F>& w, int64_t rb, int q, int64_t s0, int64_t s1, const unsigned char* codes, const unsigned char* scales,
                                      int64_t at, int n, float (&acc)[MT][4]) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int64_t half = w.KS * 32, runs = w.KS * (64 / F::RUN);
#pragma unroll
    for (int m = 0; m < MT; m++) acc[m][0] = acc[m][1] = acc[m][2] = acc[m][3] = 0.f;
    for (int64_t s = s0; s < s1; s++) {
        const int64_t step = (rb * w.KS + s) * 4 + q;
        const uint4 a = __ldg(w.codes + step * 32 + lane);
        const uint32_t sa = __ldg(w.scales + step * 16 + g + 8 * (t & 1));
#pragma unroll
        for (int m = 0; m < MT; m++) {
            const int r = 8 * m + g;
            uint32_t b0 = 0, b1 = 0, sb = 0;
            if (r < n) {
                const uint32_t* c = (const uint32_t*)(codes + (at + r) * half + s * 32) + t;
                b0 = __ldg(c), b1 = __ldg(c + 4);
                sb = __ldg((const typename F::Scales*)(scales + (at + r) * runs) + s);
            }
            if (8 * m < n) F::mma(acc[m], a, b0, b1, sa, sb);
        }
    }
}

// Y [M, O] = X W^T, X rounded (`round`): a block a row block and 8 MT rows; four warps a half of the columns, a quarter of the row block each. The halves meet
// in shared memory, so a sum is added in one order whatever M is.
template <class F, int MT>
__device__ __forceinline__ void linear(const unsigned char* data, const unsigned char* blocks, int64_t O, int64_t K, int64_t M, const unsigned char* codes,
                                       const unsigned char* scales, void* Y, int wide) {
    __shared__ float4 first[4][32][MT];
    const Pack<F> w(data, blocks, O, K);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, q = warp & 3, h = warp >> 2;
    const int64_t rb = blockIdx.x, at = (int64_t)blockIdx.y * 8 * MT, mid = (w.KS + 1) / 2;
    const int n = (int)min((int64_t)(8 * MT), M - at);
    float acc[MT][4];
    steps<F, MT>(w, rb, q, h ? mid : 0, h ? w.KS : mid, codes, scales, at, n, acc);
    if (h == 0) {
#pragma unroll
        for (int m = 0; m < MT; m++) first[q][lane][m] = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
    }
    __syncthreads();
    if (h == 0) return;
    const float own = __ldg(&w.own[rb].x);
#pragma unroll
    for (int m = 0; m < MT; m++) {
        const float4 f = first[q][lane][m];
        const float v[4] = {(f.x + acc[m][0]) * own, (f.y + acc[m][1]) * own, (f.z + acc[m][2]) * own, (f.w + acc[m][3]) * own};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int r = 8 * m + 2 * t + (i & 1);
            if (r >= n) continue;
            const int64_t o = (at + r) * O + rb * 64 + q * 16 + g + 8 * (i >> 1);
            if (wide) ((float*)Y)[o] = v[i];
            else ((__nv_bfloat16*)Y)[o] = __float2bfloat16_rn(v[i]);
        }
    }
}

// The experts' product of a plan's pairs, X's rows rounded in the plan's order (`round`), as glib::mma_moe_body gives it: a block a unit of 64 rows of a hit
// expert, 32 pairs at a time. ACT 0: a pair's sums to Y [pairs, O], or (Y32) times the pair's weight to its row of Y32 [P, O]; ACT 1 (SiLU) and 2 (GELU, tanh):
// act(gate) x up to Y [pairs, O / 2], the gate the first half of the expert's rows.
template <class F, int ACT>
__device__ __forceinline__ void moe(const unsigned char* data, const unsigned char* blocks, int64_t rows, int64_t O, int64_t K, const int* plan, int E,
                                    const unsigned char* codes, const unsigned char* scales, const float* weights, __nv_bfloat16* Y, float* Y32) {
    constexpr int MT = 4;
    __shared__ float4 first[4][32][MT];
    if ((int)blockIdx.y >= __ldg(plan)) return;  // (no expert this far down the hits)
    const Pack<F> w(data, blocks, rows, K);
    const int *start = plan + 1 + E + blockIdx.y, *order = plan + 2 + 2 * E;
    const int e = __ldg(plan + 1 + blockIdx.y), p0 = __ldg(start), p1 = __ldg(start + 1);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, q = warp & 3, h = warp >> 2;
    // (with a gate the second four warps have the up's rows, else the second half of the columns)
    const int64_t gate_rb = (int64_t)e * (O / 64) + blockIdx.x, rb = gate_rb + (ACT && h ? O / 128 : 0), mid = ACT ? (h ? 0 : w.KS) : (w.KS + 1) / 2;
    const float own = __ldg(&w.own[gate_rb].x), own_up = ACT ? __ldg(&w.own[gate_rb + O / 128].x) : 0.f;
    const int64_t O_out = ACT ? O / 2 : O;
    for (int at = p0; at < p1; at += 8 * MT) {
        const int n = min(8 * MT, p1 - at);
        float acc[MT][4];
        steps<F, MT>(w, rb, q, h ? mid : 0, h ? w.KS : mid, codes, scales, at, n, acc);
        if (h == 0) {
#pragma unroll
            for (int m = 0; m < MT; m++) first[q][lane][m] = make_float4(acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        }
        __syncthreads();
        if (h == 1) {
#pragma unroll
            for (int m = 0; m < MT; m++) {
                const float4 f4 = first[q][lane][m];
                const float f[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int r = 8 * m + 2 * t + (i & 1);
                    if (r >= n) continue;
                    const int64_t o = (int64_t)blockIdx.x * 64 + q * 16 + g + 8 * (i >> 1);
                    if constexpr (ACT != 0) {
                        const float gate = f[i] * own, up = acc[m][i] * own_up;
                        Y[(int64_t)(at + r) * O_out + o] = __float2bfloat16_rn((ACT == 1 ? glib::silu(gate) : glib::gelu_tanh(gate)) * up);
                    } else {
                        const float v = (f[i] + acc[m][i]) * own;
                        if (Y32) {
                            const int j = __ldg(order + at + r);
                            Y32[(int64_t)j * O + o] = v * weights[j];
                        } else {
                            Y[(int64_t)(at + r) * O_out + o] = __float2bfloat16_rn(v);
                        }
                    }
                }
            }
        }
        __syncthreads();  // (`first` is written again)
    }
}

}  // namespace fp4b

#define FP4B_KERNELS(F, NAME) \
    extern "C" __global__ void __launch_bounds__(128) fp4b_round_##NAME(const __nv_bfloat16* x, int64_t K, const unsigned char* blocks, int64_t per, const int* plan, int E, int64_t k, int gather, unsigned char* codes, unsigned char* scales) { \
        waits_first(); \
        fp4b::round<fp4b::F>(x, K, blocks, per, plan, E, k, gather, codes, scales); \
    } \
    extern "C" __global__ void __launch_bounds__(256) fp4b_linear_##NAME##_1(const unsigned char* data, const unsigned char* blocks, int64_t O, int64_t K, int64_t M, const unsigned char* codes, const unsigned char* scales, void* y, int wide) { \
        waits_first(); \
        fp4b::linear<fp4b::F, 1>(data, blocks, O, K, M, codes, scales, y, wide); \
    } \
    extern "C" __global__ void __launch_bounds__(256) fp4b_linear_##NAME##_4(const unsigned char* data, const unsigned char* blocks, int64_t O, int64_t K, int64_t M, const unsigned char* codes, const unsigned char* scales, void* y, int wide) { \
        waits_first(); \
        fp4b::linear<fp4b::F, 4>(data, blocks, O, K, M, codes, scales, y, wide); \
    } \
    extern "C" __global__ void __launch_bounds__(256) fp4b_moe_##NAME(const unsigned char* data, const unsigned char* blocks, int64_t rows, int64_t O, int64_t K, const int* plan, int E, const unsigned char* codes, const unsigned char* scales, const float* weights, __nv_bfloat16* y, float* y32, int act) { \
        waits_first(); \
        if (act == 0) fp4b::moe<fp4b::F, 0>(data, blocks, rows, O, K, plan, E, codes, scales, weights, y, y32); \
        else if (act == 1) fp4b::moe<fp4b::F, 1>(data, blocks, rows, O, K, plan, E, codes, scales, weights, y, y32); \
        else fp4b::moe<fp4b::F, 2>(data, blocks, rows, O, K, plan, E, codes, scales, weights, y, y32); \
    }
FP4B_KERNELS(Nv, nv)
FP4B_KERNELS(Mx, mx)
#undef FP4B_KERNELS

#endif
