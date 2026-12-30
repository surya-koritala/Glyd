// The products of a few rows by a GGUF file's blocks held as the file has them (gpu/glyd_gpu_kernels.h's `Gguf`, which says where every byte lies): y [M, N] = x [M, K] W^T for M of 1 to 16 rows, W's row blocks of
// 64 rows each Q4_K or Q6_K. The shape of skinny.cu's products: a block takes one row block over the whole of K, its 8 warps the pairs of steps (32 columns) in turn, a pair always on its way while one is computed.
//
// What differs is where the file's scales come in. A weight is (u - b) S or u S - O: u a code with no sign, S and O the scale and the offset of the row's run of columns (32 of them for Q4_K, 16 for Q6_K). Here the
// tensor cores multiply x by 128 + u, which a mask and the exponent bits of 128.0 make of two codes at once, and the scale is applied to the run's sum:
//   the sum of w x over a run = S (sum of (128 + u) x) - (128 S + O) (sum of x)
// where O is b S for Q6_K. The sum of x over the run is one more tile of the same products, its weights ones, so it lies in the same registers as the others. So a code costs an instruction and a scale none a weight, and
// no weight is rounded: the file's values are taken as they are, where the other products round each to bf16 first.
//
// A row's sum is added in the same order whatever M is: its bits are its own.

#define GR_WARPS 8
#define GR_Q4_K 2u  // (Gguf::Kind)
#define GR_Q6_K 3u

// a finite fp16 (the low half of h) as fp32
__device__ __forceinline__ float gr_half(uint32_t h) {
    const float m = __fmul_rn(__uint_as_float((h & 0x7FFFu) << 13), __uint_as_float(0x77800000u));
    return __uint_as_float(__float_as_uint(m) | ((h & 0x8000u) << 16));
}
// an integer below 2^23 as fp32
__device__ __forceinline__ float gr_small(uint32_t u) { return __uint_as_float(0x4B000000u | u) - 8388608.f; }

// x as B's columns for a pair of steps: column g of tile i is row 8 i + g of x, zero past the M rows; the lane's two words of each step
template <int T>
__device__ __forceinline__ void gr_x(uint32_t (&b)[T][4], const unsigned short* __restrict__ x, int K, int M, int p, int g, int t) {
#pragma unroll
    for (int i = 0; i < T; i++) {
        b[i][0] = b[i][1] = b[i][2] = b[i][3] = 0;
        if (8 * i + g < M) {
            const unsigned short* xr = x + (size_t)(8 * i + g) * K + 32 * p + 2 * t;
#pragma unroll
            for (int j = 0; j < 4; j++) b[i][j] = __ldg(reinterpret_cast<const unsigned*>(xr + 8 * j));
        }
    }
}

// c += S (run's sum of 128 + u) - B (run's sum of x), a lane's four sums of a tile: two rows of W (s, b: of the first and of the second) by two rows of x
__device__ __forceinline__ void gr_add(float (&acc)[4], const float (&c)[4], const float (&one)[4], float s0, float s1, float b0, float b1) {
    acc[0] = fmaf(s0, c[0], fmaf(-b0, one[0], acc[0]));
    acc[1] = fmaf(s0, c[1], fmaf(-b0, one[1], acc[1]));
    acc[2] = fmaf(s1, c[2], fmaf(-b1, one[0], acc[2]));
    acc[3] = fmaf(s1, c[3], fmaf(-b1, one[1], acc[3]));
}

__device__ __forceinline__ void gr_zero(float (&c)[4]) { c[0] = c[1] = c[2] = c[3] = 0.f; }

// 128 + the four-bit codes of the weights 2 PR and 2 PR + 1 of a lane's step (skinny.cu `sk_pair`), as bf16x2
template <int N, int JH>
__device__ __forceinline__ uint32_t gr_code4(uint2 lo01, uint2 lo23) {
    constexpr int K4 = 4 * (2 * (N & 1) + JH);
    const uint32_t w = N < 2 ? lo01.x : N < 4 ? lo01.y : N < 6 ? lo23.x : lo23.y;
    return ((w >> K4) & 0x000F000Fu) | 0x43004300u;
}
// the same of six bits, their high two in two words
template <int N, int JH>
__device__ __forceinline__ uint32_t gr_code6(uint2 lo01, uint2 lo23, uint32_t hi, uint32_t hi2) {
    constexpr int SH = 2 * ((2 * N + JH) & 7);
    const uint32_t hw = 2 * N + JH < 8 ? hi : hi2;
    return gr_code4<N, JH>(lo01, lo23) | ((SH >= 4 ? hw >> (SH - 4) : hw << (4 - SH)) & 0x00300030u);
}

// ---- Q4_K: a pair of steps is one run of a scale and an offset -------------------------------------------------------------------------------------------
struct GrPair4 {
    uint2 a01, a23, b01, b23;  // the codes of the two steps
    uint4 d0, d1, sc;          // the unit's d and dmin (fp16) of the lane's eight rows, and the run's scale and offset (a byte each)
};
__device__ __forceinline__ GrPair4 gr_load4(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales, int p, int lane, int lg) {
    GrPair4 r;
    const unsigned char* a = codes + (size_t)p * 1024 + 8 * lane;
    r.a01 = __ldcs(reinterpret_cast<const uint2*>(a));
    r.a23 = __ldcs(reinterpret_cast<const uint2*>(a + 256));
    r.b01 = __ldcs(reinterpret_cast<const uint2*>(a + 512));
    r.b23 = __ldcs(reinterpret_cast<const uint2*>(a + 768));
    const int g = lane >> 2;
    const unsigned char* q = scales + (size_t)(p >> lg) * (256 + (128 << lg));
    r.d0 = __ldg(reinterpret_cast<const uint4*>(q) + 2 * g);
    r.d1 = __ldg(reinterpret_cast<const uint4*>(q) + 2 * g + 1);
    r.sc = __ldg(reinterpret_cast<const uint4*>(q + 256 + 128 * (p & ((1 << lg) - 1))) + g);
    return r;
}
// the scale and what the sum of x is multiplied by, of a row: `d` its d and dmin, `q` its scale and offset in the low half
__device__ __forceinline__ void gr_scale4(uint32_t d, uint32_t q, float& s, float& b) {
    s = __fmul_rn(gr_half(d), gr_small(q & 0xFFu));
    b = fmaf(s, 128.f, __fmul_rn(gr_half(d >> 16), gr_small((q >> 8) & 0xFFu)));
}
template <int Q, int T>
__device__ __forceinline__ void gr_tile4(const GrPair4& w, uint32_t d0, uint32_t d1, uint32_t sc, float (&acc)[T][4][4], const float (&one)[T][4], const uint32_t (&x)[T][4]) {
    float s0, b0, s1, b1;
    gr_scale4(d0, sc, s0, b0);
    gr_scale4(d1, sc >> 16, s1, b1);
    const uint32_t a[4] = {gr_code4<2 * Q, 0>(w.a01, w.a23), gr_code4<2 * Q + 1, 0>(w.a01, w.a23), gr_code4<2 * Q, 1>(w.a01, w.a23), gr_code4<2 * Q + 1, 1>(w.a01, w.a23)};
    const uint32_t b[4] = {gr_code4<2 * Q, 0>(w.b01, w.b23), gr_code4<2 * Q + 1, 0>(w.b01, w.b23), gr_code4<2 * Q, 1>(w.b01, w.b23), gr_code4<2 * Q + 1, 1>(w.b01, w.b23)};
#pragma unroll
    for (int i = 0; i < T; i++) {
        float c[4];
        gr_zero(c);
        mma16816(c, a, x[i][0], x[i][1]);
        mma16816(c, b, x[i][2], x[i][3]);
        gr_add(acc[i][Q], c, one[i], s0, s1, b0, b1);
    }
}
template <int T>
__device__ __forceinline__ void gr_rows4(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ x_, int K, int M, int lg, int warp, int lane, float (&acc)[T][4][4]) {
    const unsigned short* x = reinterpret_cast<const unsigned short*>(x_);
    const int pairs = K >> 5;
    const unsigned char* scales = codes + (size_t)K * 32;  // (K / 16 steps of 512 bytes)
    const uint32_t ones[4] = {0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u};
    if (warp >= pairs) return;
    GrPair4 cur = gr_load4(codes, scales, warp, lane, lg);
    for (int p = warp; p < pairs; p += GR_WARPS) {
        GrPair4 nxt;
        const bool more = p + GR_WARPS < pairs;
        if (more) nxt = gr_load4(codes, scales, p + GR_WARPS, lane, lg);
        uint32_t bx[T][4];
        gr_x<T>(bx, x, K, M, p, lane >> 2, lane & 3);
        float one[T][4];
#pragma unroll
        for (int i = 0; i < T; i++) {
            gr_zero(one[i]);
            mma16816(one[i], ones, bx[i][0], bx[i][1]);
            mma16816(one[i], ones, bx[i][2], bx[i][3]);
        }
        gr_tile4<0, T>(cur, cur.d0.x, cur.d0.y, cur.sc.x, acc, one, bx);
        gr_tile4<1, T>(cur, cur.d0.z, cur.d0.w, cur.sc.y, acc, one, bx);
        gr_tile4<2, T>(cur, cur.d1.x, cur.d1.y, cur.sc.z, acc, one, bx);
        gr_tile4<3, T>(cur, cur.d1.z, cur.d1.w, cur.sc.w, acc, one, bx);
        if (more) cur = nxt;
    }
}

// ---- Q6_K: each step a run of a scale, whose bias is 32 ---------------------------------------------------------------------------------------------------
struct GrPair6 {
    uint2 a01, a23, b01, b23;
    uint32_t ah, ah2, bh, bh2;  // the codes' high two bits
    uint4 d;                    // the unit's d of the lane's eight rows
    uint2 sa, sb;               // the two steps' scales, a signed byte a row
};
__device__ __forceinline__ GrPair6 gr_load6(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales, int p, int lane, int lg) {
    GrPair6 r;
    const unsigned char* a = codes + (size_t)p * 1536;
    r.ah = __ldcs(reinterpret_cast<const unsigned*>(a + 4 * lane));
    r.ah2 = __ldcs(reinterpret_cast<const unsigned*>(a + 128 + 4 * lane));
    r.a01 = __ldcs(reinterpret_cast<const uint2*>(a + 256 + 8 * lane));
    r.a23 = __ldcs(reinterpret_cast<const uint2*>(a + 512 + 8 * lane));
    r.bh = __ldcs(reinterpret_cast<const unsigned*>(a + 768 + 4 * lane));
    r.bh2 = __ldcs(reinterpret_cast<const unsigned*>(a + 896 + 4 * lane));
    r.b01 = __ldcs(reinterpret_cast<const uint2*>(a + 1024 + 8 * lane));
    r.b23 = __ldcs(reinterpret_cast<const uint2*>(a + 1280 + 8 * lane));
    const int g = lane >> 2;
    const unsigned char* q = scales + (size_t)(p >> lg) * (128 + (128 << lg));
    r.d = __ldg(reinterpret_cast<const uint4*>(q) + g);
    const unsigned char* run = q + 128 + 128 * (p & ((1 << lg) - 1));
    r.sa = __ldg(reinterpret_cast<const uint2*>(run) + g);
    r.sb = __ldg(reinterpret_cast<const uint2*>(run + 64) + g);
    return r;
}
__device__ __forceinline__ float gr_scale6(uint32_t d, uint32_t q) { return __fmul_rn(gr_half(d), gr_small((q & 0xFFu) ^ 0x80u) - 128.f); }
template <int Q, int T>
__device__ __forceinline__ void gr_tile6(uint2 lo01, uint2 lo23, uint32_t hi, uint32_t hi2, uint32_t d, uint32_t sc, float (&acc)[T][4][4], const float (&one)[T][4], const uint32_t (&x)[T][4], int j) {
    const float s0 = gr_scale6(d, sc), s1 = gr_scale6(d >> 16, sc >> 8), b0 = 160.f * s0, b1 = 160.f * s1;
    const uint32_t a[4] = {gr_code6<2 * Q, 0>(lo01, lo23, hi, hi2), gr_code6<2 * Q + 1, 0>(lo01, lo23, hi, hi2), gr_code6<2 * Q, 1>(lo01, lo23, hi, hi2), gr_code6<2 * Q + 1, 1>(lo01, lo23, hi, hi2)};
#pragma unroll
    for (int i = 0; i < T; i++) {
        float c[4];
        gr_zero(c);
        mma16816(c, a, x[i][j], x[i][j + 1]);
        gr_add(acc[i][Q], c, one[i], s0, s1, b0, b1);
    }
}
template <int T>
__device__ __forceinline__ void gr_step6(uint2 lo01, uint2 lo23, uint32_t hi, uint32_t hi2, uint4 d, uint2 sc, float (&acc)[T][4][4], const uint32_t (&x)[T][4], int j) {
    const uint32_t ones[4] = {0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u};
    float one[T][4];
#pragma unroll
    for (int i = 0; i < T; i++) {
        gr_zero(one[i]);
        mma16816(one[i], ones, x[i][j], x[i][j + 1]);
    }
    gr_tile6<0, T>(lo01, lo23, hi, hi2, d.x, sc.x, acc, one, x, j);
    gr_tile6<1, T>(lo01, lo23, hi, hi2, d.y, sc.x >> 16, acc, one, x, j);
    gr_tile6<2, T>(lo01, lo23, hi, hi2, d.z, sc.y, acc, one, x, j);
    gr_tile6<3, T>(lo01, lo23, hi, hi2, d.w, sc.y >> 16, acc, one, x, j);
}
template <int T>
__device__ __forceinline__ void gr_rows6(const unsigned char* __restrict__ codes, const unsigned char* __restrict__ x_, int K, int M, int lg, int warp, int lane, float (&acc)[T][4][4]) {
    const unsigned short* x = reinterpret_cast<const unsigned short*>(x_);
    const int pairs = K >> 5;
    const unsigned char* scales = codes + (size_t)K * 48;  // (K / 16 steps of 768 bytes)
    if (warp >= pairs) return;
    GrPair6 cur = gr_load6(codes, scales, warp, lane, lg);
    for (int p = warp; p < pairs; p += GR_WARPS) {
        GrPair6 nxt;
        const bool more = p + GR_WARPS < pairs;
        if (more) nxt = gr_load6(codes, scales, p + GR_WARPS, lane, lg);
        uint32_t bx[T][4];
        gr_x<T>(bx, x, K, M, p, lane >> 2, lane & 3);
        gr_step6<T>(cur.a01, cur.a23, cur.ah, cur.ah2, cur.d, cur.sa, acc, bx, 0);
        gr_step6<T>(cur.b01, cur.b23, cur.bh, cur.bh2, cur.d, cur.sb, acc, bx, 2);
        if (more) cur = nxt;
    }
}

template <int T>
__device__ __forceinline__ void gguf_rows(const unsigned char* data, const unsigned* table, const unsigned short* x, unsigned short* y, int N, int K, int M, bool wide) {
    __shared__ float red[GR_WARPS][64][8 * T];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    // (the row block's place, its type and whether its units are halves: `Gguf::block`)
    const uint32_t at = table[blockIdx.x], kind = at & 15u;
    const int lg = 3 - (int)((at >> 4) & 1u);
    const unsigned char* codes = data + (size_t)(at >> 5) * 128;
    float acc[T][4][4];
#pragma unroll
    for (int i = 0; i < T; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) gr_zero(acc[i][q]);
    if (kind == GR_Q4_K) gr_rows4<T>(codes, reinterpret_cast<const unsigned char*>(x), K, M, lg, warp, lane, acc);
    else gr_rows6<T>(codes, reinterpret_cast<const unsigned char*>(x), K, M, lg, warp, lane, acc);
#pragma unroll
    for (int i = 0; i < T; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
            red[warp][16 * q + g][8 * i + 2 * t] = acc[i][q][0];
            red[warp][16 * q + g][8 * i + 2 * t + 1] = acc[i][q][1];
            red[warp][16 * q + 8 + g][8 * i + 2 * t] = acc[i][q][2];
            red[warp][16 * q + 8 + g][8 * i + 2 * t + 1] = acc[i][q][3];
        }
    __syncthreads();
    if (threadIdx.x < 64)
        for (int m = 0; m < M; m++) {
            float v = 0.f;
#pragma unroll
            for (int w = 0; w < GR_WARPS; w++) v += red[w][threadIdx.x][m];
            sk_put(y, (size_t)m * N + (size_t)blockIdx.x * 64 + threadIdx.x, v, wide);
        }
}
extern "C" __global__ void __launch_bounds__(256, 2) ggufrows8(const unsigned char* data, const unsigned* table, const unsigned short* x, unsigned short* y, int N, int K, int M, int wide) {
    gguf_rows<1>(data, table, x, y, N, K, M, wide != 0);
}
extern "C" __global__ void __launch_bounds__(256, 2) ggufrows16(const unsigned char* data, const unsigned* table, const unsigned short* x, unsigned short* y, int N, int K, int M, int wide) {
    gguf_rows<2>(data, table, x, y, N, K, M, wide != 0);
}
