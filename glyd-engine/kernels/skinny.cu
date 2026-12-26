// The skinny products of the four-, five- and six-bit block layouts (gpu/glyd_gpu.cu's Int4, Int5 and Int6; glyd-gpu/src/pack.rs has their bytes): y [M, N] = x [M, K] W^T for M of 1 to 48 rows, which is what a decode step
// (and the verification of a few drafts) asks of a model's always-on matrices. The library's tensor-core path pads M and leaves the memory half idle at these sizes; these read the steps as they are laid out, make the weights bf16
// pairs in registers and multiply them on the tensor cores, and are bound by the bytes: a large matrix is read about as fast as the GPU's memory gives it.
//
// A block takes one row block (64 rows, blockIdx.x) over the whole of K, its 8 warps taking the pairs of steps (32 columns, the span of one scale) in turn: warp w the pairs w, w + 8, ... so that the 8 of them read adjacent
// kilobytes. A step is 64 rows by 16 columns in the order the tensor cores take their operand (pack.rs `lane_place`): lane l = 4g + t holds, for weight i = 4n + 2jh + jl (n 0 to 7), the weight of row 8n + g and column
// 8jh + 2t + jl of the step: exactly the A fragments of four tiles of 16 rows. A step's bytes: Int4 512 (lane l's weights 0 to 15 as 8 bytes at 8 l, 16 to 31 at 256 + 8 l; a word holds 8 weights of a lane, the even ones (jl 0)
// in its low half's nibbles 0 to 3 and the odd ones in nibbles 4 to 7), Int5 640 (a word of high bits at 4 l, then the same 512 bytes of low nibbles at 128), Int6 768 (two words of high bits, 2 bits a weight, at 4 l and
// 128 + 4 l, then the low nibbles as Int4's at 256). The scales: 128 bytes a pair of steps, the (g, n) row's at 2 (8 g + n). A weight is (code - 8) s (Int4), (code - 16) s (Int5) or (code - 32) s (Int6), s the bf16 scale,
// rounded to bf16 once, as the library does.
//
// A warp has the pair it computes and the next one on their way, so a matrix of few row blocks (a hidden size of 2,048 to 3,840: 32 to 60) has few bytes on the way at once, too few to keep the memory busy while the blocks
// compute. The kernels that ask (ASK) have the pair after those on its way into L2 too; the split ones (SPLIT) also run a row block's 8 warps as two blocks of 4, for a GPU most of whose processors would be idle, and the last of
// the two to end adds the 8 sums. A warp's pairs and the order in which the warps' sums are added are the same in every form: the same bits. `skinny.rs` picks (`form`).

#define SK_WARPS 8


// one step's registers: the words of lane l (lo01 the first 8 bytes, lo23 the next 8), and the words of high bits (Int5: hi; Int6: hi, hi2)
struct SkStep {
    uint2 lo01, lo23;
    unsigned hi, hi2;
};

template <int BITS>
__device__ __forceinline__ SkStep sk_load_step(const unsigned char* __restrict__ step, int lane) {
    SkStep s;
    s.hi = s.hi2 = 0;
    if (BITS == 4) {
        s.lo01 = __ldcs(reinterpret_cast<const uint2*>(step + 8 * lane));
        s.lo23 = __ldcs(reinterpret_cast<const uint2*>(step + 256 + 8 * lane));
    } else if (BITS == 5) {
        s.hi = __ldcs(reinterpret_cast<const unsigned*>(step + 4 * lane));
        s.lo01 = __ldcs(reinterpret_cast<const uint2*>(step + 128 + 8 * lane));
        s.lo23 = __ldcs(reinterpret_cast<const uint2*>(step + 384 + 8 * lane));
    } else {
        s.hi = __ldcs(reinterpret_cast<const unsigned*>(step + 4 * lane));
        s.hi2 = __ldcs(reinterpret_cast<const unsigned*>(step + 128 + 4 * lane));
        s.lo01 = __ldcs(reinterpret_cast<const uint2*>(step + 256 + 8 * lane));
        s.lo23 = __ldcs(reinterpret_cast<const uint2*>(step + 512 + 8 * lane));
    }
    return s;
}

// A pair of steps and its scales
struct SkPair {
    SkStep a, b;
    uint4 sc;
};

template <int BITS>
__device__ __forceinline__ SkPair sk_load_pair(const unsigned char* __restrict__ d0, const unsigned char* __restrict__ b0, int p, int lane) {
    constexpr int SB = BITS == 4 ? 512 : BITS == 5 ? 640 : 768;
    SkPair r;
    r.a = sk_load_step<BITS>(d0 + (size_t)(2 * p) * SB, lane);
    r.b = sk_load_step<BITS>(d0 + (size_t)(2 * p + 1) * SB, lane);
    r.sc = __ldg(reinterpret_cast<const uint4*>(b0 + (size_t)p * 128 + 16 * (lane >> 2)));
    return r;
}

// ---- the tensor cores' form -------------------------------------------------------------------------------------------------------------------------
// The same products with the weights made bf16 pairs and multiplied on the tensor cores (mma.sync m16n8k16, the weights as A, the up to 8 rows of x as B's columns): a step's 32 weights of a lane are the A fragments of 4 tiles of
// 16 rows, and the code of two weights (even and odd column) sits in one 32-bit word at 16 bits apart, which is bf16x2's layout: a mask and the exponent bits of 128.0 make 128 + code, one fused multiply-add takes the bias off and
// a second multiplies by the scale (rounded to bf16 once, as the library's dequantization does). The cost of a weight no longer grows with the rows: 2 to 3 instructions a weight at 4 to 6 bits, whatever the number of rows.

__device__ __forceinline__ uint32_t sk_fma2(uint32_t a, uint32_t b, uint32_t c) {
#if defined(__HIP_PLATFORM_AMD__) || defined(GLYD_TURING)
    // (fp32 FMAs rounded to bf16: one rounding where the fp32 sum is exact, as in the uses below: 128 + code less its bias, a bf16 times a scale)
    return pack_bf16(fmaf(glyd_bf_lo(a), glyd_bf_lo(b), glyd_bf_lo(c)), fmaf(glyd_bf_hi(a), glyd_bf_hi(b), glyd_bf_hi(c)));
#else
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#endif
}

// the weights 2 PR and 2 PR + 1 of a lane's step (PR = 2 N + JH: rows 8 N + g, columns 8 JH + 2 t and +1) times the scale pair `sc2`, as bf16x2. X (the exact four-bit layout, Int4H: Int4's codes,
// a scale of its own form): `sc2` is the run's scale as an fp32's bits, and each weight round_bf16((code - 8) s), the product exact in fp32 and rounded once, as the library's Int4H.
template <int BITS, int N, int JH, bool X = false>
__device__ __forceinline__ uint32_t sk_pair(const SkStep& s, uint32_t sc2) {
    constexpr int PR = 2 * N + JH;
    constexpr int K4 = 4 * (2 * (N & 1) + JH);
    const uint32_t wq = N < 2 ? s.lo01.x : N < 4 ? s.lo01.y : N < 6 ? s.lo23.x : s.lo23.y;
    uint32_t code = (wq >> K4) & 0x000F000Fu;
    if constexpr (X) {
        const float sc = __uint_as_float(sc2);
        const float a = __uint_as_float(0x4B000000u | (code & 0xFu)) - 8388616.f, b = __uint_as_float(0x4B000000u | (code >> 16)) - 8388616.f;
        __nv_bfloat162 v = __floats2bfloat162_rn(__fmul_rn(a, sc), __fmul_rn(b, sc));
        return *reinterpret_cast<uint32_t*>(&v);
    }
    if (BITS == 5) {
        // (the high bits: weight 2 PR at bit PR and weight 2 PR + 1 at bit PR + 16, moved to bits 4 and 20)
        const uint32_t h = PR >= 4 ? s.hi >> (PR - 4) : s.hi << (4 - PR);
        code |= h & 0x00100010u;
    } else if (BITS == 6) {
        constexpr int SH = 2 * (PR & 7);
        const uint32_t hw = PR < 8 ? s.hi : s.hi2;
        const uint32_t h = SH >= 4 ? hw >> (SH - 4) : hw << (4 - SH);
        code |= h & 0x00300030u;
    }
    code |= 0x43004300u;  // (bf16 128 + code)
    constexpr uint32_t NEG_BIAS = BITS == 4 ? 0xC308C308u : BITS == 5 ? 0xC310C310u : 0xC320C320u;  // -(128 + bias) as bf16: -136, -144, -160
    return sk_fma2(sk_fma2(code, 0x3F803F80u, NEG_BIAS), sc2, 0x80008000u);
}

// tile q of 16 rows of W by T tiles of 8 rows of x: the weights of the lane made once, multiplied by each tile's columns (b's words j and j + 1)
template <int BITS, int Q, bool X, int T>
__device__ __forceinline__ void sk_tile(const SkStep& st, uint32_t s0, uint32_t s1, float (&c)[T][4][4], const uint32_t (&b)[T][4], int j) {
    uint32_t a[4];
    a[0] = sk_pair<BITS, 2 * Q, 0, X>(st, s0);
    a[1] = sk_pair<BITS, 2 * Q + 1, 0, X>(st, s1);
    a[2] = sk_pair<BITS, 2 * Q, 1, X>(st, s0);
    a[3] = sk_pair<BITS, 2 * Q + 1, 1, X>(st, s1);
#pragma unroll
    for (int i = 0; i < T; i++) mma16816(c[i][Q], a, b[i][j], b[i][j + 1]);
}

// an Int4H scale (bit 15 the sign, bits 11-14 the exponent over the pack's base, bits 0-10 the top of a 12-bit significand) as an fp32's bits
__device__ __forceinline__ uint32_t sk_scale_h(uint32_t h, uint32_t base) {
    return ((h & 0x8000u) << 16) | ((((h >> 11) & 0xFu) + base) << 23) | ((h & 0x7FFu) << 12);
}

template <int BITS, int Q, bool X, int T>
__device__ __forceinline__ void sk_tiles(const SkPair& pr, uint32_t sw, float (&c)[T][4][4], const uint32_t (&b)[T][4], uint32_t base) {
    const uint32_t s0 = X ? sk_scale_h(sw & 0xFFFFu, base) : __byte_perm(sw, 0, 0x1010), s1 = X ? sk_scale_h(sw >> 16, base) : __byte_perm(sw, 0, 0x3232);
    sk_tile<BITS, Q, X, T>(pr.a, s0, s1, c, b, 0);
    sk_tile<BITS, Q, X, T>(pr.b, s0, s1, c, b, 2);
}

// A pair of steps and its scales asked into L2: a lane a line of 128 bytes.
template <int BITS>
__device__ __forceinline__ void sk_ask_pair(const unsigned char* __restrict__ d0, const unsigned char* __restrict__ b0, int p, int lane) {
    constexpr int SB = BITS == 4 ? 512 : BITS == 5 ? 640 : 768, LINES = 2 * SB / 128;
    if (lane <= LINES) ask_l2(lane < LINES ? d0 + (size_t)(2 * p) * SB + 128 * lane : b0 + (size_t)p * 128);
}

// Output i of a product: its sum rounded to bf16, or, where `wide`, as it is, y then floats (a head's logits).
__device__ __forceinline__ void sk_put(unsigned short* y, size_t i, float v, bool wide) {
    if (wide) reinterpret_cast<float*>(y)[i] = v;
    else y[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

// T: the tiles of 8 rows of x, up to 8 T rows in one read of the weights (17 to 48 rows: 16 users and a guessed token or two each). A row's sum is the same whatever T is: its own column of a tile, the same order.
// ASK: the pair two turns of the warp ahead asked into L2 as a pair is computed.
// SPLIT: blocks a row block (blockIdx.y), 8 / SPLIT warps each. Over 1, their sums meet in `parts` ([row blocks][warps][M][64]) and `done` counts a row block's blocks, 0 before and after a launch. Returns whether this block wrote y.
template <int BITS, bool X, int T, bool ASK, int SPLIT>
__device__ __forceinline__ bool skinny_mma_t(const unsigned char* __restrict__ data, const unsigned char* __restrict__ blocks, const unsigned short* __restrict__ x, unsigned short* __restrict__ y, int N, int K, int M, uint32_t base, bool wide, float (*red)[64][16], float* __restrict__ parts, int* __restrict__ done) {
    constexpr int WARPS = SK_WARPS / SPLIT;
    constexpr int SB = BITS == 4 ? 512 : BITS == 5 ? 640 : 768;
    const int ks = K >> 4, pairs = ks >> 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int chain = SPLIT == 1 ? warp : blockIdx.y * WARPS + warp;
    const unsigned char* d0 = data + (size_t)blockIdx.x * ks * SB;
    const unsigned char* b0 = blocks + (size_t)blockIdx.x * pairs * 128;
    float acc[T][4][4];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
        for (int i = 0; i < T; i++) acc[i][q][0] = acc[i][q][1] = acc[i][q][2] = acc[i][q][3] = 0.f;
    if (chain < pairs) {
        SkPair cur = sk_load_pair<BITS>(d0, b0, chain, lane);
        for (int p = chain; p < pairs; p += SK_WARPS) {
            // (asked before the next pair is loaded, where the fewest registers are in use: after it, the exact four-bit kernel kept some on the stack)
            if (ASK && p + 2 * SK_WARPS < pairs) sk_ask_pair<BITS>(d0, b0, p + 2 * SK_WARPS, lane);
            SkPair nxt;
            const bool more = p + SK_WARPS < pairs;
            if (more) nxt = sk_load_pair<BITS>(d0, b0, p + SK_WARPS, lane);
            // x as B's columns: column g of tile i is row 8 i + g of x (zero past the M rows); the lane's two pairs of columns of each step
            uint32_t bx[T][4];
#pragma unroll
            for (int i = 0; i < T; i++) {
                bx[i][0] = bx[i][1] = bx[i][2] = bx[i][3] = 0;
                if (8 * i + g < M) {
                    const unsigned short* xr = x + (size_t)(8 * i + g) * K + 32 * p + 2 * t;
#pragma unroll
                    for (int j = 0; j < 4; j++) bx[i][j] = __ldg(reinterpret_cast<const unsigned*>(xr + 8 * j));
                }
            }
            sk_tiles<BITS, 0, X, T>(cur, cur.sc.x, acc, bx, base);
            sk_tiles<BITS, 1, X, T>(cur, cur.sc.y, acc, bx, base);
            sk_tiles<BITS, 2, X, T>(cur, cur.sc.z, acc, bx, base);
            sk_tiles<BITS, 3, X, T>(cur, cur.sc.w, acc, bx, base);
            if (more) cur = nxt;
        }
    }
    // C: tile q, rows 16 q + g and 16 q + 8 + g, columns 2 t and 2 t + 1 (the rows of x): the warps' partial sums in shared memory, 16 rows of x at a time, added in a fixed order
    static_assert(T <= 2 || SPLIT == 1, "the sums two blocks meet in are of 16 rows of x");
#pragma unroll
    for (int h = 0; 2 * h < T; h++) {
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int i = 0; i < 2 && 2 * h + i < T; i++) {
                const float(&c)[4] = acc[2 * h + i][q];
                red[warp][16 * q + g][8 * i + 2 * t] = c[0];
                red[warp][16 * q + g][8 * i + 2 * t + 1] = c[1];
                red[warp][16 * q + 8 + g][8 * i + 2 * t] = c[2];
                red[warp][16 * q + 8 + g][8 * i + 2 * t + 1] = c[3];
            }
        __syncthreads();
        if (SPLIT == 1 && threadIdx.x < 64) {
            const int rows = T <= 2 ? M : min(M - 16 * h, 16);
            for (int m = 0; m < rows; m++) {
                float v = 0.f;
#pragma unroll
                for (int w = 0; w < SK_WARPS; w++) v += red[w][threadIdx.x][m];
                sk_put(y, (size_t)(16 * h + m) * N + (size_t)blockIdx.x * 64 + threadIdx.x, v, wide);
            }
        }
        if (2 * h + 2 < T) __syncthreads();
    }
    if constexpr (SPLIT > 1) {
        // the block's sums out, then counted in; the last block of the row block adds all 8 warps' in the order of the one block below
        __shared__ int left;
        float* mine = parts + (size_t)blockIdx.x * SK_WARPS * M * 64;
        for (int i = threadIdx.x; i < WARPS * M * 64; i += 32 * WARPS) {
            const int o = i & 63, m = (i >> 6) % M, w = (i >> 6) / M;
            mine[((blockIdx.y * WARPS + w) * M + m) * 64 + o] = red[w][o][m];
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            left = SPLIT - 1 - atomicAdd(done + blockIdx.x, 1);
            if (left == 0) done[blockIdx.x] = 0;
        }
        __syncthreads();
        if (left != 0) return false;
        __threadfence();
        for (int i = threadIdx.x; i < M * 64; i += 32 * WARPS) {
            const int o = i & 63, m = i >> 6;
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < SK_WARPS; w++) v += __ldcg(mine + (w * M + m) * 64 + o);
            sk_put(y, (size_t)m * N + (size_t)blockIdx.x * 64 + o, v, wide);
        }
    }
    return true;
}

// the entry points: the shared partial sums [warps][64 rows of W][16 rows of x], and a second tile of rows of x where M is over 8
template <int BITS, bool X, bool ASK, int SPLIT = 1>
__device__ __forceinline__ void skinny_entry(const unsigned char* data, const unsigned char* blocks, const unsigned short* x, unsigned short* y, int N, int K, int M, uint32_t base, bool wide, float* parts = nullptr, int* done = nullptr) {
    __shared__ float red[SK_WARPS / SPLIT][64][16];
    const bool wrote = M > 8 ? skinny_mma_t<BITS, X, 2, ASK, SPLIT>(data, blocks, x, y, N, K, M, base, wide, red, parts, done) : skinny_mma_t<BITS, X, 1, ASK, SPLIT>(data, blocks, x, y, N, K, M, base, wide, red, parts, done);
    (void)wrote;  // (in every form the one block of a row block that wrote its 64 rows of y goes on here: the place for work that follows them)
}
// (each form is a kernel of its own: with the asking behind a test in it, the plain one was slower on matrices of 3,840 rows at 1 row, RTX 4080 SUPER)
#define SKINNY(NAME, BITS, ASK) \
    extern "C" __global__ void __launch_bounds__(256, 2) skinny##NAME(const unsigned char* data, const unsigned char* blocks, const unsigned short* x, unsigned short* y, int N, int K, int M, int wide) { waits_first(); skinny_entry<BITS, false, ASK>(data, blocks, x, y, N, K, M, 0, wide != 0); }
SKINNY(x4, 4, false)
SKINNY(x5, 5, false)
SKINNY(x6, 6, false)
SKINNY(a4, 4, true)
SKINNY(a5, 5, true)
SKINNY(a6, 6, true)
// the exact four-bit layout (Int4H): Int4's steps, its own scales over `base` (the pack's tiers[1])
#define SKINNY_H(NAME, ASK) \
    extern "C" __global__ void __launch_bounds__(256, 2) skinny##NAME(const unsigned char* data, const unsigned char* blocks, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide) { waits_first(); skinny_entry<4, true, ASK>(data, blocks, x, y, N, K, M, base, wide != 0); }
SKINNY_H(x4h, false)
SKINNY_H(a4h, true)
// split over two blocks, asking L2 ahead (`base` is the exact four-bit layout's alone; Int6 is not split: skinny.rs, `form`)
#define SKINNY_SPLIT(NAME, BITS, X) \
    extern "C" __global__ void __launch_bounds__(128, 4) skinny##NAME(const unsigned char* data, const unsigned char* blocks, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, float* parts, int* done, int wide) { waits_first(); skinny_entry<BITS, X, true, 2>(data, blocks, x, y, N, K, M, base, wide != 0, parts, done); }
SKINNY_SPLIT(s4, 4, false)
SKINNY_SPLIT(s5, 5, false)
SKINNY_SPLIT(s4h, 4, true)
// 17 to 48 rows of x, T tiles of 8 on one read of the weights: up to 24 rows, 32 and 48, by their own loads (l), asking L2 ahead (a), or asking with one block a processor and so twice the registers (o). `base` as above.
template <int BITS, bool X, int T, bool ASK>
__device__ __forceinline__ void skinny_tiles(const unsigned char* data, const unsigned char* blocks, const unsigned short* x, unsigned short* y, int N, int K, int M, uint32_t base, bool wide) {
    __shared__ float red[SK_WARPS][64][16];
    skinny_mma_t<BITS, X, T, ASK, 1>(data, blocks, x, y, N, K, M, base, wide, red, nullptr, nullptr);
}
#define SKINNY_T(NAME, BITS, X, T, ASK, PER) \
    extern "C" __global__ void __launch_bounds__(256, PER) skinny##NAME(const unsigned char* data, const unsigned char* blocks, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide) { waits_first(); skinny_tiles<BITS, X, T, ASK>(data, blocks, x, y, N, K, M, base, wide != 0); }
SKINNY_T(t3l4, 4, false, 3, false, 2)
SKINNY_T(t3a4, 4, false, 3, true, 2)
SKINNY_T(t4l4, 4, false, 4, false, 2)
SKINNY_T(t4o4, 4, false, 4, true, 1)
SKINNY_T(t6o4, 4, false, 6, true, 1)
SKINNY_T(t3l5, 5, false, 3, false, 2)
SKINNY_T(t3a5, 5, false, 3, true, 2)
SKINNY_T(t4l5, 5, false, 4, false, 2)
SKINNY_T(t4o5, 5, false, 4, true, 1)
SKINNY_T(t6o5, 5, false, 6, true, 1)
SKINNY_T(t3l6, 6, false, 3, false, 2)
SKINNY_T(t3a6, 6, false, 3, true, 2)
SKINNY_T(t4l6, 6, false, 4, false, 2)
SKINNY_T(t4o6, 6, false, 4, true, 1)
SKINNY_T(t6o6, 6, false, 6, true, 1)
SKINNY_T(t3l4h, 4, true, 3, false, 2)
SKINNY_T(t3a4h, 4, true, 3, true, 2)
SKINNY_T(t4l4h, 4, true, 4, false, 2)
SKINNY_T(t4o4h, 4, true, 4, true, 1)
SKINNY_T(t6o4h, 4, true, 6, true, 1)
