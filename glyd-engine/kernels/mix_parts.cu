// The gated residuals' mix (residual.cu `hc_gated`; kind `Residual::GatedStreams`) with its low-rank products cut over the GPU's processors, for the four-, five- and six-bit block layouts (src/mix_parts.rs picks; included
// after skinny.cu, whose steps, scales and tensor-core products of a pair of weights these are):
//
// mix_down*: the down product [R, ns D] with the activation, and the inject product [ns, ns D] (bf16) with the weights it makes, on the same rows of normed streams. The matrix is short, so its blocks of 64 outputs alone
// leave most processors idle: a block here takes a PART of the columns of one of them, the inject product's rows being one more, and the parts' sums (fp32) are added in the columns' order, by the last block of the 64 outputs
// to end (a few rows), or by mix_sums, a launch of its own in which every processor adds some (more rows).
// mix_up*: the up product [ns D, R] with the mix: a block takes 32 values of a row and their gates of all ns streams, so that the gates are never written to memory.
//
// The parts are cut by the shape of the matrix alone, and a row of x is a column of its own of the tensor cores' tile: a row's sums are the same bits at any number of rows in the launch.
// Inputs one accumulator of the tensor cores adds in a row: 64 in mix_down (a warp's two pairs), at most R in mix_up. The sums of the parts and of the warps are added as fp32, to the nearest.

#define MIX_PAIRS 20  // the pairs of steps (32 columns each) of a part
#define MIX_WARPS 10  // the warps of a block of mix_down: two pairs of its part each, both on their way from memory at once
#define MIX_RUN 10    // the pairs of steps whose columns mix_up has in shared memory at a time
#define MIX_ROWS 64   // the most rows a block takes on one read of its weights; `per`, a launch's: 16, 32 or 64, the fewest whose blocks have a processor each (src/mix_parts.rs)

// The mean's silu, and the weight of a block's output over a stream, by hc_gated's and the row steps' arithmetic (MEAN_SILU): each result rounded to bf16 as a tensor of its own.
__device__ __forceinline__ float mix_r(float x) { return b2f(f2b(x)); }
__device__ __forceinline__ bf16 mix_silu(float sum, int ns) {
    const float x = mix_r(mix_r(sum) / (float)ns);
    return f2b(x * hc_sig(x));
}
__device__ __forceinline__ float mix_weight(float sum, int ns) { return 2.f * mix_r(hc_sig(mix_r(mix_r(sum) / (float)ns))); }

// Two values as a bf16 pair, each rounded once.
__device__ __forceinline__ uint32_t mix_pack(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}
// A gate's sigmoid by the hardware's own exponential and reciprocal, which are good to about 22 bits: a bf16 keeps 8 of them.
__device__ __forceinline__ float mix_gate(float x) {
#if defined(__HIP_PLATFORM_AMD__)
    return hc_sig(x);
#else
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(r) : "f"(1.f + __expf(-x)));
    return r;
#endif
}

// Output o of row t of the 64 outputs `rb` of the down product, or, past its RB blocks of them, the inject product's.
__device__ __forceinline__ void mix_put(bf16* mid, float* inj, int t, int rb, int o, int R, int ns, float sum) {
    if (rb < (R >> 6)) mid[(size_t)t * R + rb * 64 + o] = mix_silu(sum, ns);
    else inj[(size_t)t * ns + o] = mix_weight(sum, ns);
}

// The A fragments of a step's 16 outputs N (sk_pair's weights with the scale pair `sw`).
template <int BITS, bool X, int N>
__device__ __forceinline__ void mix_weights(uint32_t (&a)[4], const SkStep& st, uint32_t sw, uint32_t base) {
    const uint32_t s0 = X ? sk_scale_h(sw & 0xFFFFu, base) : __byte_perm(sw, 0, 0x1010), s1 = X ? sk_scale_h(sw >> 16, base) : __byte_perm(sw, 0, 0x3232);
    a[0] = sk_pair<BITS, 2 * N, 0, X>(st, s0);
    a[1] = sk_pair<BITS, 2 * N + 1, 0, X>(st, s1);
    a[2] = sk_pair<BITS, 2 * N, 1, X>(st, s0);
    a[3] = sk_pair<BITS, 2 * N + 1, 1, X>(st, s1);
}

// A row's 32 columns, read 16 bytes a lane by its four lanes, as the tile wants them: lane t's four words the four lanes' words t. (Two rounds of a 4 x 4 turn: halves between lanes two apart, then words between neighbours.)
__device__ __forceinline__ void mix_turn(uint32_t (&b)[4], const uint4& r, int t) {
    const bool hi = t & 2, odd = t & 1;
    const uint32_t s0 = __shfl_xor_sync(0xffffffffu, hi ? r.x : r.z, 2), s1 = __shfl_xor_sync(0xffffffffu, hi ? r.y : r.w, 2);
    const uint32_t a0 = hi ? s0 : r.x, a1 = hi ? s1 : r.y, a2 = hi ? r.z : s0, a3 = hi ? r.w : s1;
    const uint32_t v0 = __shfl_xor_sync(0xffffffffu, odd ? a0 : a1, 1), v1 = __shfl_xor_sync(0xffffffffu, odd ? a2 : a3, 1);
    b[0] = odd ? v0 : a0, b[1] = odd ? a1 : v0, b[2] = odd ? v1 : a2, b[3] = odd ? a3 : v1;
}

// Block (part, 64 outputs or the inject product, tile of `per` rows). parts: [tiles][R / 64 + 1][parts][per][64] fp32; done: a count for each [tile][R / 64 + 1], 0 before and after a launch. `apart`: the parts are left to
// mix_sums. `only`: the inject product alone (grid y 1), its parts [tiles][parts][per][4].
// A warp makes its two pairs' weights once, in registers, and takes the rows by them 16 at a time, the next 16 on their way meanwhile.
// (T: the tiles of 8 rows a round takes, 1 for a block of up to 8 rows, else 2; INJECT: the block is the inject product's. Straight code for each: a round has no test of a tile, a pair or a matrix inside. A pair past the last
// column is zeros times zeros.)
#define MIX_REDS 16
template <int BITS, bool X, bool INJECT, int T>
__device__ __forceinline__ void mix_rounds(float (&red)[MIX_WARPS][MIX_REDS][68], const unsigned char* __restrict__ data, const unsigned char* __restrict__ blocks, const bf16* __restrict__ W, const bf16* __restrict__ x, float* mine,
                                           int K, int ns, int m, int m0, int rb, uint32_t base, int wide) {
    constexpr int SB = BITS == 4 ? 512 : BITS == 5 ? 640 : 768, THREADS = 32 * MIX_WARPS, Q = INJECT ? 1 : 4, ITEMS = (8 * T * 64 + THREADS - 1) / THREADS;
    const int pairs = K >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, outs = INJECT ? ns : 64;
    const int first = blockIdx.x * MIX_PAIRS + warp;
    const bf16* xr = x + (size_t)(m0 + g) * K + 32 * first + 8 * t;
    const bool on[2] = {first < pairs, first + MIX_WARPS < pairs};
    // (all the loads issued before the first weight is made)
    SkPair w[2];
    uint32_t v[2][4];
    uint4 next[2][T];
    const auto ask = [&](int h) {
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int i = 0; i < T; i++)
                next[u][i] = on[u] && 16 * h + 8 * i + g < m ? __ldg(reinterpret_cast<const uint4*>(xr + (size_t)(16 * h + 8 * i) * K + 32 * MIX_WARPS * u)) : make_uint4(0, 0, 0, 0);
    };
#pragma unroll
    for (int u = 0; u < 2; u++) {
        const int p = on[u] ? first + u * MIX_WARPS : 0;  // (one past the last reads the first, and is zeroed below)
        if (!INJECT) {
            w[u] = sk_load_pair<BITS>(data + (size_t)rb * (K >> 4) * SB, blocks + (size_t)rb * pairs * 128, p, lane);
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++) v[u][j] = on[u] && g < ns ? __ldg(reinterpret_cast<const uint32_t*>(W + (size_t)g * K + 32 * p + 2 * t + 8 * j)) : 0u;
        }
    }
    ask(0);
    uint32_t a[2][2][Q][4];
#pragma unroll
    for (int u = 0; u < 2; u++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            if constexpr (!INJECT) {
                const SkStep& st = e ? w[u].b : w[u].a;
                mix_weights<BITS, X, 0>(a[u][e][0], st, w[u].sc.x, base);
                mix_weights<BITS, X, 1>(a[u][e][1], st, w[u].sc.y, base);
                mix_weights<BITS, X, 2>(a[u][e][2], st, w[u].sc.z, base);
                mix_weights<BITS, X, 3>(a[u][e][3], st, w[u].sc.w, base);
#pragma unroll
                for (int q = 0; q < 4 * Q; q++) a[u][e][q >> 2][q & 3] = on[u] ? a[u][e][q >> 2][q & 3] : 0u;
            } else {
                a[u][e][0][0] = v[u][2 * e], a[u][e][0][1] = 0u, a[u][e][0][2] = v[u][2 * e + 1], a[u][e][0][3] = 0u;
            }
        }
    for (int h = 0; 16 * h < m; h++) {
        uint32_t bx[2][T][4];
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int i = 0; i < T; i++) mix_turn(bx[u][i], next[u][i], t);
        if (16 * (h + 1) < m) ask(h + 1);
        float acc[T][Q][4];
#pragma unroll
        for (int i = 0; i < T; i++)
#pragma unroll
            for (int q = 0; q < Q; q++) acc[i][q][0] = acc[i][q][1] = acc[i][q][2] = acc[i][q][3] = 0.f;
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int e = 0; e < 2; e++)
#pragma unroll
                for (int i = 0; i < T; i++)
#pragma unroll
                    for (int q = 0; q < Q; q++) mma16816(acc[i][q], a[u][e][q], bx[u][i][2 * e], bx[u][i][2 * e + 1]);
#pragma unroll
        for (int i = 0; i < T; i++)
#pragma unroll
            for (int q = 0; q < Q; q++) {
                red[warp][8 * i + 2 * t][16 * q + g] = acc[i][q][0];
                red[warp][8 * i + 2 * t + 1][16 * q + g] = acc[i][q][1];
                red[warp][8 * i + 2 * t][16 * q + 8 + g] = acc[i][q][2];
                red[warp][8 * i + 2 * t + 1][16 * q + 8 + g] = acc[i][q][3];
            }
        __syncthreads();
        // (the warps' sums added in the warps' order: the part's)
        float s[ITEMS];
#pragma unroll
        for (int l = 0; l < ITEMS; l++) {
            const int j = threadIdx.x + l * THREADS, o = j & 63, r = j >> 6;
            if (r >= 8 * T || o >= outs) continue;
            s[l] = red[0][r][o];
#pragma unroll
            for (int k = 1; k < MIX_WARPS; k++) s[l] += red[k][r][o];
        }
#pragma unroll
        for (int l = 0; l < ITEMS; l++) {
            const int j = threadIdx.x + l * THREADS, o = j & 63, r = 16 * h + (j >> 6);
            if (j < 8 * T * 64 && r < m && o < outs) mine[r * wide + o] = s[l];
        }
        __syncthreads();
    }
}

template <int BITS, bool X>
__device__ __forceinline__ void mix_down(const unsigned char* __restrict__ data, const unsigned char* __restrict__ blocks, const bf16* __restrict__ W, const bf16* __restrict__ x, bf16* mid, float* inj, float* parts, int* done,
                                         int K, int R, int ns, int M, uint32_t base, int apart, int only, int per) {
    constexpr int THREADS = 32 * MIX_WARPS;
    const int part = blockIdx.x, C = gridDim.x, RB = R >> 6, rb = only ? RB : blockIdx.y, z = blockIdx.z, m0 = z * per, m = min(M - m0, per), outs = rb < RB ? 64 : ns;
    // (68 words a row: a warp writes to 32 banks at a time, and reads from as many)
    __shared__ float red[MIX_WARPS][MIX_REDS][68];
    __shared__ int left;
    const int groups = only ? 1 : RB + 1, group = z * groups + (only ? 0 : rb), wide = only ? 4 : 64;
    const float* all = parts + (size_t)group * C * per * wide;
    float* mine = parts + ((size_t)group * C + part) * per * wide;
    if (rb < RB) {
        if (m > 8) mix_rounds<BITS, X, false, 2>(red, data, blocks, W, x, mine, K, ns, m, m0, rb, base, wide);
        else mix_rounds<BITS, X, false, 1>(red, data, blocks, W, x, mine, K, ns, m, m0, rb, base, wide);
    } else {
        mix_rounds<BITS, X, true, 2>(red, data, blocks, W, x, mine, K, ns, m, m0, rb, base, wide);
    }
    if (apart) return;
    // counted in after its sums are out: the last block of the 64 outputs adds all the parts'
    __threadfence();
    if (threadIdx.x == 0) {
        int* n = done + group;
        left = C - 1 - atomicAdd(n, 1);
        if (left == 0) *n = 0;
    }
    __syncthreads();
    if (left != 0) return;
    __threadfence();
    for (int i = threadIdx.x; i < m * 64; i += THREADS) {
        const int o = i & 63, r = i >> 6;
        if (o >= outs) continue;
        float s = 0.f;
        for (int c = 0; c < C; c += 16) {
            float p[16];
#pragma unroll
            for (int k = 0; k < 16; k++) p[k] = c + k < C ? __ldcg(all + ((size_t)(c + k) * per + r) * wide + o) : 0.f;
#pragma unroll
            for (int k = 0; k < 16; k++) s = c + k == 0 ? p[0] : c + k < C ? s + p[k] : s;
        }
        mix_put(mid, inj, m0 + r, rb, o, R, ns, s);
    }
}

// The parts mix_down left (`apart`), added in the columns' order: a block takes a row and 256 outputs. inj 0: no inject product.
extern "C" __global__ void __launch_bounds__(256) mix_sums(const float* parts, bf16* mid, float* inj, int C, int R, int ns, int per) {
    waits_first();
    const int t = blockIdx.x, z = t / per, r = t % per, i = blockIdx.y * 256 + threadIdx.x, rb = i >> 6, o = i & 63, RB = R >> 6;
    if (rb > RB || (rb == RB && (!inj || o >= ns))) return;
    const float* p = parts + (((size_t)(z * (RB + 1) + rb) * C * per + r) * 64 + o);
    float s = 0.f;
    for (int c = 0; c < C; c += 16) {
        float v[16];
#pragma unroll
        for (int k = 0; k < 16; k++) v[k] = c + k < C ? __ldg(p + (size_t)(c + k) * per * 64) : 0.f;
#pragma unroll
        for (int k = 0; k < 16; k++) s = c + k == 0 ? v[0] : c + k < C ? s + v[k] : s;
    }
    mix_put(mid, inj, t, rb, o, R, ns, s);
}

// Half of a lane's words of a step: the 32 outputs `half` of its row block, as the first 32 of a step have them.
template <int BITS>
__device__ __forceinline__ SkStep mix_load_half(const unsigned char* __restrict__ step, int lane, int half) {
    SkStep s;
    s.hi = s.hi2 = 0;
    s.lo23 = make_uint2(0, 0);
    if (BITS == 4) {
        s.lo01 = __ldg(reinterpret_cast<const uint2*>(step + 256 * half + 8 * lane));
    } else if (BITS == 5) {
        s.hi = __ldg(reinterpret_cast<const uint32_t*>(step + 4 * lane)) >> (8 * half);
        s.lo01 = __ldg(reinterpret_cast<const uint2*>(step + 128 + 256 * half + 8 * lane));
    } else {
        s.hi = __ldg(reinterpret_cast<const uint32_t*>(step + 128 * half + 4 * lane));
        s.lo01 = __ldg(reinterpret_cast<const uint2*>(step + 256 + 256 * half + 8 * lane));
    }
    return s;
}

// mix_up's shared memory: the rows' words, 16 bytes past a multiple of 128 apart (a warp's 8 rows in banks of their own); then, in the same place, the warps' sums of a lot of rows, their rows as far apart.
union MixShared {
    uint32_t x[MIX_ROWS][MIX_RUN * 16 + 4];
    float red[8][MIX_ROWS / 2][36];
};

// h [M, D] = the mean over a row's ns streams of bf16(bf16(sigmoid(gate)) xn), the gate the up product mid [M, R] W^T, W [ns D, R]. Block (32 values, tile of `per` rows): each stream's product by 8 / ns warps, which take the
// pairs of steps in turn, their sums added in the warps' order; the rows of mid staged in shared memory, MIX_RUN pairs' columns at a time (MixShared), which every stream's warps read.
// T: the tiles of 8 rows the block's rows fill, up to a power of two: straight code for each, no test of a tile inside.
template <int BITS, bool X, int T>
__device__ __forceinline__ void mix_up_tiles(MixShared& sh, const unsigned char* __restrict__ data, const unsigned char* __restrict__ blocks, const bf16* __restrict__ mid, const bf16* __restrict__ xn, bf16* h, int D, int R, int ns, int M, uint32_t base, int m0, int m) {
    constexpr int SB = BITS == 4 ? 512 : BITS == 5 ? 640 : 768, RUN = MIX_RUN, MOST = 5, ROWS = 8 * T, STAGED = (ROWS * RUN * 4 + 255) / 256;
    constexpr int LOT = T > 4 ? 4 : T, AT = 8 * LOT, ITEMS = (ROWS * 16 + 255) / 256, HERE = (AT * 16 + 255) / 256;  // (the sums meet a lot of tiles at a time)
    const int half = blockIdx.x & 1, d0 = blockIdx.x * 32, pairs = R >> 5;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const float mean = 1.f / (float)ns;
    const int per = 8 / ns, stream = warp / per, turn = warp % per;
    const bool on = stream < ns;
    const int rb = (stream * D >> 6) + (blockIdx.x >> 1);
    const unsigned char* dw = data + (size_t)rb * (R >> 4) * SB;
    const unsigned char* bw = blocks + (size_t)rb * pairs * 128;
    // (the streams' values on their way with the first of the weights: a word of each stream for each of the thread's places)
    uint32_t xw[ITEMS][4];
#pragma unroll
    for (int k = 0; k < ITEMS; k++) {
        const int i = threadIdx.x + 256 * k, r = i >> 4;
#pragma unroll
        for (int s = 0; s < 4; s++) xw[k][s] = r < m && s < ns ? __ldg(reinterpret_cast<const uint32_t*>(xn + ((size_t)(m0 + r) * ns + s) * D + d0 + 2 * (i & 15))) : 0u;
    }
    float acc[T][2][4];
#pragma unroll
    for (int i = 0; i < T; i++)
#pragma unroll
        for (int q = 0; q < 2; q++) acc[i][q][0] = acc[i][q][1] = acc[i][q][2] = acc[i][q][3] = 0.f;
    for (int run = 0; run < pairs; run += RUN) {
        SkStep w[MOST][2];
        uint2 sc[MOST];
#pragma unroll
        for (int u = 0; u < MOST; u++) {
            const int p = run + turn + u * per;
            if (!on || turn + u * per >= RUN || p >= pairs) continue;
            w[u][0] = mix_load_half<BITS>(dw + (size_t)(2 * p) * SB, lane, half);
            w[u][1] = mix_load_half<BITS>(dw + (size_t)(2 * p + 1) * SB, lane, half);
            sc[u] = __ldg(reinterpret_cast<const uint2*>(bw + (size_t)p * 128 + 16 * g + 8 * half));
        }
        const int wide = min(pairs - run, RUN) * 4;  // (16-byte words of a row's run)
        uint4 xs[STAGED];
#pragma unroll
        for (int k = 0; k < STAGED; k++) {
            const int i = threadIdx.x + 256 * k, r = i / (4 * RUN), c = i % (4 * RUN);
            if (r < m && c < wide) xs[k] = __ldg(reinterpret_cast<const uint4*>(mid + (size_t)(m0 + r) * R + 32 * run) + c);
        }
#pragma unroll
        for (int k = 0; k < STAGED; k++) {
            const int i = threadIdx.x + 256 * k, r = i / (4 * RUN), c = i % (4 * RUN);
            if (r < m && c < wide) *reinterpret_cast<uint4*>(&sh.x[r][4 * c]) = xs[k];
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < MOST; u++) {
            const int at = turn + u * per;
            if (!on || at >= RUN || run + at >= pairs) continue;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                uint32_t a[2][4];
                mix_weights<BITS, X, 0>(a[0], w[u][e], sc[u].x, base);
                mix_weights<BITS, X, 1>(a[1], w[u][e], sc[u].y, base);
#pragma unroll
                for (int i = 0; i < T; i++) {
                    // (rows past the last: words nobody wrote, columns of sums nobody reads)
                    const uint32_t b0 = sh.x[8 * i + g][16 * at + t + 8 * e], b1 = sh.x[8 * i + g][16 * at + t + 8 * e + 4];
                    mma16816(acc[i][0], a[0], b0, b1);
                    mma16816(acc[i][1], a[1], b0, b1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int f = 0; f < T / LOT; f++) {
        const int f0 = f * AT, mf = min(m - f0, AT);
        if (f) __syncthreads();
        if (on) {
#pragma unroll
            for (int i = 0; i < LOT; i++) {
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const float(&c)[4] = acc[f * LOT + i][q];
                    sh.red[warp][8 * i + 2 * t][16 * q + g] = c[0];
                    sh.red[warp][8 * i + 2 * t + 1][16 * q + g] = c[1];
                    sh.red[warp][8 * i + 2 * t][16 * q + 8 + g] = c[2];
                    sh.red[warp][8 * i + 2 * t + 1][16 * q + 8 + g] = c[3];
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < HERE; k++) {
            const int i = threadIdx.x + 256 * k, r = i >> 4, o = 2 * (i & 15);
            if (r >= mf) continue;
            float2 a = make_float2(0.f, 0.f);
#pragma unroll
            for (int s = 0; s < 4; s++) {
                if (s >= ns) continue;
                float2 v = *reinterpret_cast<const float2*>(&sh.red[s * per][r][o]);
                for (int j = 1; j < per; j++) {
                    const float2 u = *reinterpret_cast<const float2*>(&sh.red[s * per + j][r][o]);
                    v.x += u.x, v.y += u.y;
                }
                // (a pair of values at a time: the gate's sum, its sigmoid and the product with the stream's value each rounded to bf16)
                const float2 e = bf2(mix_pack(v.x, v.y)), w = bf2(sk_fma2(mix_pack(mix_gate(e.x), mix_gate(e.y)), xw[HERE * f + k][s], 0x80008000u));
                a.x += w.x, a.y += w.y;
            }
            *reinterpret_cast<uint32_t*>(h + (size_t)(m0 + f0 + r) * D + d0 + o) = mix_pack(a.x * mean, a.y * mean);
        }
    }
}

template <int BITS, bool X>
__device__ __forceinline__ void mix_up(const unsigned char* data, const unsigned char* blocks, const bf16* mid, const bf16* xn, bf16* h, int D, int R, int ns, int M, uint32_t base, int rows) {
    __shared__ __align__(16) MixShared sh;
    const int m0 = blockIdx.y * rows, m = min(M - m0, rows);
    if (m <= 8) mix_up_tiles<BITS, X, 1>(sh, data, blocks, mid, xn, h, D, R, ns, M, base, m0, m);
    else if (m <= 16) mix_up_tiles<BITS, X, 2>(sh, data, blocks, mid, xn, h, D, R, ns, M, base, m0, m);
    else if (m <= 32) mix_up_tiles<BITS, X, 4>(sh, data, blocks, mid, xn, h, D, R, ns, M, base, m0, m);
    else mix_up_tiles<BITS, X, 8>(sh, data, blocks, mid, xn, h, D, R, ns, M, base, m0, m);
}

#define MIX_KERNELS(L, BITS, X) \
    extern "C" __global__ void __launch_bounds__(320, 1) mix_down##L(const unsigned char* data, const unsigned char* blocks, const bf16* w, const bf16* x, bf16* mid, float* inj, float* parts, int* done, int K, int R, int ns, int M, unsigned base, int apart, int only, int per) { waits_first(); mix_down<BITS, X>(data, blocks, w, x, mid, inj, parts, done, K, R, ns, M, base, apart, only, per); } \
    extern "C" __global__ void __launch_bounds__(256, 1) mix_up##L(const unsigned char* data, const unsigned char* blocks, const bf16* mid, const bf16* xn, bf16* h, int D, int R, int ns, int M, unsigned base, int per) { waits_first(); mix_up<BITS, X>(data, blocks, mid, xn, h, D, R, ns, M, base, per); }
MIX_KERNELS(l4, 4, false)
MIX_KERNELS(l5, 5, false)
MIX_KERNELS(l6, 6, false)
MIX_KERNELS(l4h, 4, true)
