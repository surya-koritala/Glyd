// The mixture-of-experts layer's own kernels (included by engine.cu; src/moe.rs runs them): the router and the pieces around the experts' two products. The products themselves are the library's
// (glyd_gpu_mma_moe over E experts' packs stacked as one matrix; glyd_gpu_moe_way sorts the pairs, a token's k choices, by expert). bf16 in memory, fp32 inside, one rounding where vLLM's fused MoE
// rounds once. The router's own arithmetic is fp32 (a DeepSeek-style router is computed in it); the logits of a bf16 gate are rounded to bf16 where moe_select reads them.
// Nothing here reads a result on the host: the experts a token takes stay on the device from the logits to the weighted sum, so a decode step's layers capture into the CUDA graph.

#define MOE_FULL 0xffffffffu
#define MOE_SIGMOID 1  // moe_select's flags: the scores by sigmoid (else softmax over the experts)
#define MOE_RENORM 2   // the chosen scores divided by their sum
#define MOE_BF16 4     // the logits rounded to bf16 first (the gate is a bf16 Linear)
#define MOE_SQRTSP 8   // the scores by sqrt(softplus) (DeepSeek-V4; softplus is the logit itself past 20, as torch's)
#define MOE_TWO 16     // with MOE_SIGMOID: two routers' logits a token, [2 E], an expert's score sigmoid(l) + sigmoid(l') (ERNIE's)
#define MOE_CHOSEN 32  // with softmax scores and MOE_RENORM: the softmax over the chosen logits alone, the scores exp(l - max) not divided by their sum (Cohere2 MoE's)
#define MOE_LBIAS 64   // with MOE_SIGMOID: the bias added to the logits for the choice, not to the scores: the k largest of l + bias, weighed by sigmoid(l) (Kolibri-1's)
#define MOE_GZERO 128  // with groups: an expert of a group not kept has a choice score of 0, not of minus infinity: chosen where fewer than k kept ones are above 0 (A.X-K2's)
#define MOE_WBF16 16777216  // each chosen weight rounded to bf16 after the scale (a router a reader holds in bf16: Ergo's); bit 24, past the groups' bits
#define MOE_GROUPS_SHIFT 8  // the flags' bits 8 to 15: the experts' groups, the choice made inside the best of them (0: no groups); at most 32
#define MOE_KEEP_SHIFT 16   // bits 16 to 23: the groups kept

// 8 bf16 of a 16-byte load as floats (exact).
__device__ __forceinline__ void moe_bf8(const uint4 q, float* f) {
    f[0] = __uint_as_float(q.x << 16);
    f[1] = __uint_as_float(q.x & 0xffff0000u);
    f[2] = __uint_as_float(q.y << 16);
    f[3] = __uint_as_float(q.y & 0xffff0000u);
    f[4] = __uint_as_float(q.z << 16);
    f[5] = __uint_as_float(q.z & 0xffff0000u);
    f[6] = __uint_as_float(q.w << 16);
    f[7] = __uint_as_float(q.w & 0xffff0000u);
}

__device__ __forceinline__ float moe_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(MOE_FULL, v, o));
    return v;
}

// The largest and the smallest of a warp's whole numbers, on every lane: one instruction from Ampere on, five exchanges elsewhere.
__device__ __forceinline__ int moe_warp_most(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(MOE_FULL, v);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int u = __shfl_xor_sync(MOE_FULL, v, o);
        v = u > v ? u : v;
    }
    return v;
#endif
}
__device__ __forceinline__ int moe_warp_least(int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_min_sync(MOE_FULL, v);
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int u = __shfl_xor_sync(MOE_FULL, v, o);
        v = u < v ? u : v;
    }
    return v;
#endif
}

// ---- the router ------------------------------------------------------------------------------------------------------------------------
// logits [T, E] (fp32) = x [T, H] W^T for the router's bf16 W [E, H] and the rows of x (xs elements apart): fp32 sums (two bf16 multiply exactly in fp32), nothing rounded after. Block (2 experts,
// 8 tokens), 256 threads: 4 warps an expert, each a quarter of its row of W read once for the 8 tokens, the lanes' sums added, then the quarters' in order (more blocks, a shorter chain a warp: a decode
// step's router on a datacenter GPU waited on its row's loads one after another). H a multiple of 8; x, W and xs * 2 bytes 16-byte aligned. (Also the shared expert's gate: E = 1, W the gate's [1, H].)
extern "C" __global__ void __launch_bounds__(256) moe_logits(const bf16* x, int xs, const bf16* W, float* logits, int T, int E, int H) {
    waits_first();
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, e = blockIdx.x * 2 + (w >> 2), q = w & 3, t0 = blockIdx.y * 8;
    __shared__ float red[2][8][4];
    const int H8 = H >> 3, c0 = q * H8 / 4, c1 = (q + 1) * H8 / 4;
    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = 0.f;
    if (e < E) {
        const uint4* wv = reinterpret_cast<const uint4*>(W + (size_t)e * H);
#pragma unroll 4
        for (int c = c0 + lane; c < c1; c += 32) {
            float wf[8];
            moe_bf8(wv[c], wf);
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (t0 + j < T) {
                    float v[8];
                    moe_bf8(reinterpret_cast<const uint4*>(x + (size_t)(t0 + j) * xs)[c], v);
#pragma unroll
                    for (int i = 0; i < 8; i++) acc[j] = fmaf(v[i], wf[i], acc[j]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float sj = warp_sum(acc[j]);
        if (lane == 0) red[w >> 2][j][q] = sj;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const int ee = threadIdx.x >> 3, j = threadIdx.x & 7, e2 = blockIdx.x * 2 + ee;
        if (e2 < E && t0 + j < T) logits[(size_t)(t0 + j) * E + e2] = ((red[ee][j][0] + red[ee][j][1]) + red[ee][j][2]) + red[ee][j][3];
    }
}

// moe_logits for many tokens, bit for bit: the same quarters of a row, the same chain a lane, the same order of the sums. Block (4 experts, 8 tokens), 128 threads, a warp a quarter for all 4 experts: the tokens'
// rows are read once for 4 experts where moe_logits reads them for each. An expert or a token past the last reads the last one's row, and its sum is not kept.
extern "C" __global__ void __launch_bounds__(128) moe_logits_many(const bf16* x, int xs, const bf16* W, float* logits, int T, int E, int H) {
    waits_first();
    const int q = threadIdx.x >> 5, lane = threadIdx.x & 31, e0 = blockIdx.x * 4, t0 = blockIdx.y * 8;
    __shared__ float red[4][8][4];
    const int H8 = H >> 3, c0 = q * H8 / 4, c1 = (q + 1) * H8 / 4;
    const uint4 *wv[4], *xv[8];
    float acc[4][8];
#pragma unroll
    for (int e = 0; e < 4; e++) {
        wv[e] = reinterpret_cast<const uint4*>(W + (size_t)min(e0 + e, E - 1) * H);
#pragma unroll
        for (int j = 0; j < 8; j++) acc[e][j] = 0.f;
    }
#pragma unroll
    for (int j = 0; j < 8; j++) xv[j] = reinterpret_cast<const uint4*>(x + (size_t)min(t0 + j, T - 1) * xs);
#pragma unroll 1
    for (int c = c0 + lane; c < c1; c += 32) {
        float wf[4][8];
#pragma unroll
        for (int e = 0; e < 4; e++) moe_bf8(wv[e][c], wf[e]);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float v[8];
            moe_bf8(xv[j][c], v);
#pragma unroll
            for (int e = 0; e < 4; e++)
#pragma unroll
                for (int i = 0; i < 8; i++) acc[e][j] = fmaf(v[i], wf[e][i], acc[e][j]);
        }
    }
#pragma unroll
    for (int e = 0; e < 4; e++)
#pragma unroll
        for (int j = 0; j < 8; j++) {
            const float sj = warp_sum(acc[e][j]);
            if (lane == 0) red[e][j][q] = sj;
        }
    __syncthreads();
    if (threadIdx.x < 32) {
        const int e = lane >> 3, j = lane & 7;
        if (e0 + e < E && t0 + j < T) logits[(size_t)(t0 + j) * E + e0 + e] = ((red[e][j][0] + red[e][j][1]) + red[e][j][2]) + red[e][j][3];
    }
}

// The router's logits of a pass of many tokens on the tensor cores: moe_logits' sums (bf16 by bf16, exact in fp32) in another order, so other last bits, and a token's own whatever tokens are beside it.
// Block (32 experts, 64 tokens), a warp a quarter of the rows' columns, 16 at a time, the quarters added in order. H a multiple of 16; what is past the last expert or token reads the last one's row and is not kept.
extern "C" __global__ void __launch_bounds__(128) moe_logits_tiles(const bf16* x, int xs, const bf16* W, float* logits, int T, int E, int H) {
    waits_first();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int MT = 4, NT = 4;
    extern __shared__ __align__(16) float red[];  // [4 quarters][16 MT tokens][8 NT experts]
    const int q = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, S = H / 16, e0 = blockIdx.x * 8 * NT, t0 = blockIdx.y * 16 * MT;
    const uint32_t *xp[MT][2], *wp[NT];
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int h = 0; h < 2; h++) xp[m][h] = reinterpret_cast<const uint32_t*>(x + (size_t)min(t0 + 16 * m + 8 * h + g, T - 1) * xs) + t;
#pragma unroll
    for (int n = 0; n < NT; n++) wp[n] = reinterpret_cast<const uint32_t*>(W + (size_t)min(e0 + 8 * n + g, E - 1) * H) + t;
    float d[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT * NT * 4; i++) d[i / (NT * 4)][i / 4 % NT][i % 4] = 0.f;
#pragma unroll 2
    for (int s = q * S / 4; s < (q + 1) * S / 4; s++) {
        uint32_t a[MT][4], b[NT][2];
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
            for (int i = 0; i < 4; i++) a[m][i] = __ldg(xp[m][i & 1] + 8 * s + 2 * (i & 2));
#pragma unroll
        for (int n = 0; n < NT; n++) b[n][0] = __ldg(wp[n] + 8 * s), b[n][1] = __ldg(wp[n] + 8 * s + 4);
#pragma unroll
        for (int m = 0; m < MT; m++)
#pragma unroll
            for (int n = 0; n < NT; n++)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d[m][n][0]), "+f"(d[m][n][1]), "+f"(d[m][n][2]), "+f"(d[m][n][3])
                             : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]), "r"(b[n][0]), "r"(b[n][1]));
    }
    // (a thread holds experts 2 t and 2 t + 1 of tokens g and g + 8 of each tile)
    constexpr int EACH = 128 * MT * NT;
#pragma unroll
    for (int m = 0; m < MT; m++)
#pragma unroll
        for (int n = 0; n < NT; n++)
#pragma unroll
            for (int h = 0; h < 2; h++) reinterpret_cast<float2*>(red + q * EACH + (16 * m + 8 * h + g) * 8 * NT + 8 * n)[t] = make_float2(d[m][n][2 * h], d[m][n][2 * h + 1]);
    __syncthreads();
#pragma unroll 1
    for (int i = threadIdx.x; i < EACH; i += 128) {
        const int tok = t0 + i / (8 * NT), e = e0 + i % (8 * NT);
        if (tok < T && e < E) logits[(size_t)tok * E + e] = ((red[i] + red[EACH + i]) + red[2 * EACH + i]) + red[3 * EACH + i];
    }
#else
    __trap();  // (never launched: `experts_hopper::many`)
#endif
}

// A token's experts and their weights from its logits [E]: a warp a token, a lane's experts lane + 32 i in registers (N * 32 >= E). The scores: softmax over the experts (with MOE_CHOSEN
// exp(l - max) undivided, the softmax over the chosen ones once RENORM divides them), or sigmoid; the k largest of the
// scores (+ bias [E] where there is one: the bias picks, the score weighs; with softmax scores it is the expert cache's -1e30 for an expert a pack left out), largest first, equal ones by the smaller expert; their scores divided by their sum + 1e-20 (RENORM),
// times escale[expert] (Gemma 4's per-expert scale) where there is one, times scale (routed_scaling_factor). ids [T, k] are int64, as glyd_gpu_moe_way reads them (-1: no expert, if k > E); wts [T, k] fp32.
// With MOE_TWO the row holds two routers' logits [2 E] and an expert's score is the sum of its two sigmoids (ERNIE's two routers; the bias, the choice and
// the weights as with one). With MOE_LBIAS an expert's choice score is its logit (rounded where MOE_BF16 rounds it) plus its bias, its weight its score.
// k at most 32. With groups in the flags (MOE_GROUPS_SHIFT: G groups of E / G experts one after another, at most 32; MOE_KEEP_SHIFT: how many are kept) the
// choice is made inside the best groups: a group's score is the sum of its two largest choice scores (the scores + bias), the groups of the largest sums are
// kept (equal sums: the smaller group), and an expert of another group is never chosen (DeepSeek-V3's noaux_tc with n_group and topk_group, as Ling runs it);
// the weights are the chosen experts' own scores as without groups. With MOE_GZERO an expert of another group has a choice score of 0 and is chosen where
// fewer than k experts of the kept groups are above 0 (the reference's masked_fill of 0.0), the smaller expert first.
// BY_WARP: the choices found by the warp's own reductions (`moe_rounds`), the same experts and the same bits of their weights.
template <int N, bool BY_WARP = false>
__device__ __forceinline__ void moe_select_row(const float* row, const float* bias, const float* escale, long long* ids, float* wts, int t, int E, int k, int flags, float scale);

template <int N, bool BY_WARP = false>
__device__ __forceinline__ void moe_select_t(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T) return;  // (a whole warp)
    // (two routers: a token's row is both routers' logits, 2 E)
    moe_select_row<N, BY_WARP>(logits + (size_t)t * E * ((flags & MOE_TWO) ? 2 : 1), bias, escale, ids, wts, t, E, k, flags, scale);
}

// The k choices of a warp's row: lane r's `sid` the r-th expert (-1: none is left) and `sw` its score, from each lane's choice scores c and scores s of the experts lane + 32 i. A round is two reductions over the
// warp: the largest choice score, then the smallest expert that has it. After vLLM's selectTopkFullWarp (csrc/moe/topk_softmax_kernels.cu; Apache License 2.0; Copyright (c) 2024, The vLLM team, and NVIDIA
// CORPORATION & AFFILIATES: adapted from TensorRT-LLM). Changed here: a choice score may be below zero (a bias, an expert that is out), so it is compared as a whole number that orders as the score does with the two
// zeros one, and the score that weighs is carried beside it; every lane looks through its scores again in every round, since a warp's lanes wait for the one that has to; and an expert of no choice score
// (minus infinity, or no number) is never chosen.
template <int N>
__device__ __forceinline__ void moe_rounds(const float (&c)[N], const float (&s)[N], int lane, int k, int& sid, float& sw) {
    constexpr int GONE = -0x7fffffff - 1;  // (below the number of every score)
    int key[N];
#pragma unroll
    for (int i = 0; i < N; i++) {
        const unsigned u = __float_as_uint(c[i]);
        key[i] = c[i] > -INFINITY ? (int)((u >> 31) ? 0x80000000u - u : u) : GONE;
    }
    for (int r = 0; r < k; r++) {
        int best = key[0], mine = lane;
        float score = s[0];
#pragma unroll
        for (int i = 1; i < N; i++) {
            const bool more = key[i] > best;  // (strictly: of a lane's equal ones the smaller i, the smaller expert)
            best = more ? key[i] : best;
            mine = more ? lane + 32 * i : mine;
            score = more ? s[i] : score;
        }
        const int most = moe_warp_most(best);
        const int e = moe_warp_least(best == most ? mine : 0x7fffffff);
        const float won = __shfl_sync(MOE_FULL, score, e & 31);
        if (lane == r) {
            sid = most != GONE ? e : -1;
            sw = most != GONE ? won : 0.f;
        }
        if (r + 1 == k) break;
#pragma unroll
        for (int i = 0; i < N; i++) key[i] = lane + 32 * i == e ? GONE : key[i];
    }
}

// moe_select_t's work for token t's row of logits, on the calling warp.
template <int N, bool BY_WARP>
__device__ __forceinline__ void moe_select_row(const float* row, const float* bias, const float* escale, long long* ids, float* wts, int t, int E, int k, int flags, float scale) {
    const int lane = threadIdx.x & 31;
    float s[N], c[N];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < N; i++) {
        float l = lane + 32 * i < E ? row[lane + 32 * i] : -INFINITY;
        if (flags & MOE_BF16) l = b2f(f2b(l));
        s[i] = l;
        // (MOE_LBIAS: the choice score is the logit plus the bias, made before the logit becomes its score)
        c[i] = lane + 32 * i < E ? (bias ? l + bias[lane + 32 * i] : l) : -INFINITY;
        mx = fmaxf(mx, l);
    }
    if (flags & MOE_SQRTSP) {
#pragma unroll
        for (int i = 0; i < N; i++) s[i] = lane + 32 * i < E ? sqrtf(s[i] > 20.f ? s[i] : log1pf(expf(s[i]))) : -INFINITY;
    } else if (flags & MOE_SIGMOID) {
#pragma unroll
        for (int i = 0; i < N; i++) s[i] = lane + 32 * i < E ? 1.f / (1.f + expf(-s[i])) : -INFINITY;
        if (flags & MOE_TWO) {
            // (the second router's logits after the first's in the row: the two sigmoids added, the first's first)
#pragma unroll
            for (int i = 0; i < N; i++)
                if (lane + 32 * i < E) s[i] += 1.f / (1.f + expf(-row[E + lane + 32 * i]));
        }
    } else {
        mx = moe_warp_max(mx);
        float z = 0.f;
#pragma unroll
        for (int i = 0; i < N; i++) {
            s[i] = lane + 32 * i < E ? expf(s[i] - mx) : 0.f;
            z += s[i];
        }
        z = warp_sum(z);
        // (MOE_CHOSEN: the scores as they are, which the chosen ones' sum divides below: exp(l - max) over that sum, the softmax of the chosen logits)
        if (flags & MOE_CHOSEN) z = 1.f;
#pragma unroll
        for (int i = 0; i < N; i++) s[i] = lane + 32 * i < E ? s[i] / z : -INFINITY;
    }
    if (!(flags & MOE_LBIAS)) {
#pragma unroll
        for (int i = 0; i < N; i++) c[i] = lane + 32 * i < E ? (bias ? s[i] + bias[lane + 32 * i] : s[i]) : -INFINITY;
    }
    const int ng = (flags >> MOE_GROUPS_SHIFT) & 0xff, keep = (flags >> MOE_KEEP_SHIFT) & 0xff;
    if (ng > 0) {
        // (the choice within the best groups: lane g keeps group g's score, the sum of the two largest choice scores of its experts g per .. g per + per - 1)
        const int per = E / ng;
        float gsc = -INFINITY;
        for (int g = 0; g < ng; g++) {
            float b1 = -INFINITY, b2 = -INFINITY;  // the lane's two largest of the group
#pragma unroll
            for (int i = 0; i < N; i++) {
                const int e = lane + 32 * i;
                if (e < E && e / per == g) {
                    if (c[i] > b1) {
                        b2 = b1;
                        b1 = c[i];
                    } else if (c[i] > b2) {
                        b2 = c[i];
                    }
                }
            }
            float m1 = b1;  // the warp's largest and the lane that holds it (of equal ones the smaller lane)
            int who = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(MOE_FULL, m1, o);
                const int ow = __shfl_xor_sync(MOE_FULL, who, o);
                if (ov > m1 || (ov == m1 && ow < who)) {
                    m1 = ov;
                    who = ow;
                }
            }
            // (the second largest: the largest of what is left, the holder's own second and every other lane's first)
            const float m2 = moe_warp_max(lane == who ? b2 : b1);
            if (lane == g) gsc = m1 + m2;
        }
        unsigned kept = 0;  // the groups kept, a bit a group: every lane holds the same
        for (int r = 0; r < keep; r++) {
            float bv = gsc;
            int bi = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(MOE_FULL, bv, o);
                const int oi = __shfl_xor_sync(MOE_FULL, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            kept |= 1u << bi;
            if (lane == bi) gsc = -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < N; i++) {
            const int e = lane + 32 * i;
            if (e < E && !((kept >> (e / per)) & 1u)) c[i] = (flags & MOE_GZERO) ? 0.f : -INFINITY;
        }
    }
    float sw = 0.f;  // lane r keeps the r-th choice and its score
    int sid = -1;
    if constexpr (BY_WARP) moe_rounds<N>(c, s, lane, k, sid, sw);
    for (int r = 0; r < (BY_WARP ? 0 : k); r++) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < N; i++) {
            if (c[i] > bv) {  // (strictly: of a lane's equal ones the smaller i, the smaller expert)
                bv = c[i];
                bi = lane + 32 * i;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(MOE_FULL, bv, o);
            const int oi = __shfl_xor_sync(MOE_FULL, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float mine = 0.f;  // the winner's lane takes its score and leaves the running
#pragma unroll
        for (int i = 0; i < N; i++) {
            if (lane + 32 * i == bi) {
                mine = s[i];
                c[i] = -INFINITY;
            }
        }
        const float sc = __shfl_sync(MOE_FULL, mine, bi & 31);
        if (lane == r) {
            sid = bi < E ? bi : -1;
            sw = bi < E ? sc : 0.f;
        }
    }
    const float tot = warp_sum(lane < k ? sw : 0.f);
    float w = (flags & MOE_RENORM) ? sw / (tot + 1e-20f) : sw;
    if (escale && sid >= 0) w *= escale[sid];
    w *= scale;
    if (flags & MOE_WBF16) w = b2f(f2b(w));
    if (lane < k) {
        ids[(size_t)t * k + lane] = sid;
        wts[(size_t)t * k + lane] = w;
    }
}

// (E up to 256, 512 and 1024 experts: 8, 16 and 32 registers a lane for each of the scores and the ranks; 4 tokens a block of 128 threads.)
extern "C" __global__ void __launch_bounds__(128) moe_select8(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<8>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}
extern "C" __global__ void __launch_bounds__(128) moe_select16(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<16>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}
extern "C" __global__ void __launch_bounds__(128) moe_select32(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<32>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}
// (E up to 2,560 experts, Intern-S2-Mobius's banks: 80 registers a lane for each of the scores and the ranks, the same work as moe_select32's on more of them; what
// a lane holds past the registers a thread is given is in its local memory. 4 tokens a block of 128 threads.)
extern "C" __global__ void __launch_bounds__(128) moe_select80(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<80>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}

// moe_select8 to moe_select80 with the choices by the warp's own reductions (`moe_rounds`).
extern "C" __global__ void __launch_bounds__(128) moe_choose8(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<8, true>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}
extern "C" __global__ void __launch_bounds__(128) moe_choose16(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<16, true>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}
extern "C" __global__ void __launch_bounds__(128) moe_choose32(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<32, true>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}
extern "C" __global__ void __launch_bounds__(128) moe_choose80(const float* logits, const float* bias, const float* escale, long long* ids, float* wts, int T, int E, int k, int flags, float scale) {
    waits_first();
    moe_select_t<80, true>(logits, bias, escale, ids, wts, T, E, k, flags, scale);
}

// The experts a block of tokens chooses among together (LLaDA2's block routing, `Router::capacity`): the rows of logits [T, E] in blocks of n from the first,
// a block of 256 threads each. An expert's score of the block is its largest choice score, sigmoid(l) + bias, over the block's rows; the c largest stay (equal
// scores: the smaller expert), and every other expert's logit becomes no number in each of the block's rows, which moe_select never chooses and never adds: the
// selection after it is each token's own among those kept. With MOE_BF16 the logits are rounded to bf16 first, as moe_select rounds them. After SGLang's
// block_topk_triton (python/sglang/srt/models/llada2.py; Apache License 2.0; Copyright 2023-2026 SGLang Team).
extern "C" __global__ void __launch_bounds__(256) moe_block_choice(float* logits, const float* bias, int T, int E, int n, int c, int flags) {
    extern __shared__ float best[];  // [E]
    const int from = blockIdx.x * n;
    if (from >= T) return;  // (a whole block of threads)
    const int rows = T - from < n ? T - from : n;
    float* const L = logits + (size_t)from * E;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float m = -INFINITY;
        for (int r = 0; r < rows; r++) {
            float l = L[(size_t)r * E + e];
            if (flags & MOE_BF16) l = b2f(f2b(l));
            m = fmaxf(m, 1.f / (1.f + expf(-l)) + bias[e]);
        }
        best[e] = m;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        const float mine = best[e];
        int before = 0;  // the experts that come before it
        for (int o = 0; o < E; o++) before += best[o] > mine || (best[o] == mine && o < e);
        if (before < c) continue;
        for (int r = 0; r < rows; r++) L[(size_t)r * E + e] = __uint_as_float(0x7fc00000u);
    }
}

// ---- between the experts' two products, and after them ------------------------------------------------------------------------------------
// One exp and one tanh that the GPU and the expert cache's host compute to the bit (src/cpu_fp4.rs `exp_one`, `tanh_one`: the same constants by their bits, the same
// operations in the same order), for the activations the host computes beside the GPU (situ, the release's weighted SiLU): Cephes' expf and tanhf, relative error about 1e-7,
// as the CUDA library's expf and tanhf, which the release computes these activations with (in fp32) and which the host cannot reproduce. Every step is an IEEE operation
// rounded to nearest, the fused multiply-adds written as such and nothing else fused (__fmul_rn, __fadd_rn: nvcc contracts none of them).
__device__ __forceinline__ float moe_exp(float x) {
    if (x > __int_as_float(0x42b17218)) return INFINITY;
    if (x < __int_as_float((int)0xc2aeac50u)) return 0.f;  // (under the least normal number)
    const float n = rintf(__fmul_rn(x, __int_as_float(0x3fb8aa3b)));
    const float r = __fmaf_rn(n, __int_as_float(0x395e8083), __fmaf_rn(n, -__int_as_float(0x3f318000), x));
    float p = __int_as_float(0x39506967);
    p = __fmaf_rn(p, r, __int_as_float(0x3ab743ce));
    p = __fmaf_rn(p, r, __int_as_float(0x3c088908));
    p = __fmaf_rn(p, r, __int_as_float(0x3d2aa9c1));
    p = __fmaf_rn(p, r, __int_as_float(0x3e2aaaaa));
    p = __fmaf_rn(p, r, __int_as_float(0x3f000000));
    const float y = __fadd_rn(__fmaf_rn(p, __fmul_rn(r, r), r), 1.f);
    const int k = (int)n;
    return __fmul_rn(__fmul_rn(y, __int_as_float((k / 2 + 127) << 23)), __int_as_float((k - k / 2 + 127) << 23));
}
__device__ __forceinline__ float moe_tanh(float x) {
    const float z = fabsf(x);
    if (z > __int_as_float(0x42317218)) return copysignf(1.f, x);
    if (z >= 0.625f) return copysignf(__fsub_rn(1.f, __fdiv_rn(2.f, __fadd_rn(moe_exp(__fadd_rn(z, z)), 1.f))), x);
    const float s = __fmul_rn(x, x);
    float p = __int_as_float((int)0xbbbaf0eau);
    p = __fmaf_rn(p, s, __int_as_float(0x3ca9134e));
    p = __fmaf_rn(p, s, __int_as_float((int)0xbd5c1e2du));
    p = __fmaf_rn(p, s, __int_as_float(0x3e088393));
    p = __fmaf_rn(p, s, __int_as_float((int)0xbeaaaa99u));
    return __fmaf_rn(__fmul_rn(p, s), x, x);
}
// (steps.h's ST_SITU runs it)
// situ(g, u) = lim tanh(g / lim) / (1 + e^-g) x lin tanh(u / lin) in fp32, in that order (src/cpu_fp4.rs `situ_f32`, to the bit).
__device__ __forceinline__ float moe_situ(float g, float u, float lim, float lin) {
    const float a = __fdiv_rn(__fmul_rn(lim, moe_tanh(__fdiv_rn(g, lim))), __fadd_rn(1.f, moe_exp(-g)));
    return __fmul_rn(__fmul_rn(a, lin), moe_tanh(__fdiv_rn(u, lin)));
}

// The routed sum of a block layout's weighted second product: y [T, O] = each token's pairs that `ids` [T k] names (an id below E) added in the order of its choices in fp32 from their weighted
// rows y32 [T k, O] (the product's, kept in its workspace, and the expert cache's host's put beside them), as the product's own sum adds them (the library's moe_sum_body, which an AMD build
// does not carry), then, where x is given, the host's sums by token of the pairs it computed (x [T, O], fp32), rounded once: not the product's sum rounded and the host's added and rounded
// again. Where z is given (bf16 [T, O], the layer's input; wts [T k] the choices' weights), a pair whose id is E or past it is an expert that is the identity
// (src/moe.rs `Router::zero`, which the products routed nowhere): its weight times the token's row of z is added in its place in the order. 4 columns a thread;
// O a multiple of 4.
extern "C" __global__ void moe_sum_host(const float* y32, const long long* ids, int E, long long T, long long k, long long O, const float* x, const float* wts, const bf16* z, bf16* y) {
    const long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= T * O) return;
    const long long tok = i / O, c = i - tok * O;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    for (long long j = tok * k; j < tok * k + k; j++) {
        const long long e = ids[j];
        if (z && e >= E) {
            const float g = wts[j];
            v.x += g * b2f(z[i]);
            v.y += g * b2f(z[i + 1]);
            v.z += g * b2f(z[i + 2]);
            v.w += g * b2f(z[i + 3]);
            continue;
        }
        if (e < 0 || e >= E) continue;
        const float4 u = *reinterpret_cast<const float4*>(y32 + j * O + c);
        v.x += u.x;
        v.y += u.y;
        v.z += u.z;
        v.w += u.w;
    }
    if (x) {
        const float4 h = *reinterpret_cast<const float4*>(x + i);
        v.x += h.x;
        v.y += h.y;
        v.z += h.z;
        v.w += h.w;
    }
    y[i] = f2b(v.x);
    y[i + 1] = f2b(v.y);
    y[i + 2] = f2b(v.z);
    y[i + 3] = f2b(v.w);
}

// The heads of an FP8 stack's places in the expert cache (src/f8.rs F8Places): n heads of 8 words, `per` a place, each place's var `vmax` words after the one before. A head the store copied into place s
// holds its base from the start of its expert's own var (less than vmax); it becomes base % vmax + s vmax, which a head already set keeps: every place's heads are its own before the products, whichever were copied.
extern "C" __global__ void moe_f8_rebase(unsigned* heads, long long n, long long per, long long vmax) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) heads[i * 8] = (unsigned)((long long)heads[i * 8] % vmax + i / per * vmax);
}

// y [rows, H] += g * sh [rows, H], g = f sigmoid(gate[row]) where gate (fp32 [rows], moe_logits' with E = 1) is given, else f: the shared expert's output added to the routed experts' sum, one
// rounding. f is 1, or 1/2 where the two are averaged (the routed weights halved by the router's scale: (routed + shared) / 2, exact as a power of two). H a multiple of 8; block (row, chunk
// of 256 threads' columns).
extern "C" __global__ void moe_add(bf16* y, const bf16* sh, const float* gate, float f, int H) {
    waits_first();
    const int i = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (i >= H) return;
    const size_t at = (size_t)blockIdx.x * H + i;
    const float g = (gate ? 1.f / (1.f + expf(-gate[blockIdx.x])) : 1.f) * f;
    const uint4 av = *reinterpret_cast<const uint4*>(y + at), bv = *reinterpret_cast<const uint4*>(sh + at);
    const bf16* ap = reinterpret_cast<const bf16*>(&av);
    const bf16* bp = reinterpret_cast<const bf16*>(&bv);
    uint4 ov;
    bf16* op = reinterpret_cast<bf16*>(&ov);
#pragma unroll
    for (int k = 0; k < 8; k++) op[k] = f2b(b2f(ap[k]) + g * b2f(bp[k]));
    *reinterpret_cast<uint4*>(y + at) = ov;
}

// The experts' sum where each pair's row is its own (the FP8 experts' second product, src/f8.rs): inv[pair] = its row in the plan's order (plan [2 + 2E + P]: glyd_gpu_moe_way's), then
// y [T, H] = each token's rows [P, H] times its choices' weights wts [T k], summed in fp32 in the order of its choices, rounded once. A pair whose id (ids [T k]: what the plan was made of) is outside
// 0 to E - 1 has no row and adds nothing. A thread a pair; a thread 8 columns of a token.
extern "C" __global__ void moe_inv(const int* plan, int* inv, int P, int E) {
    waits_first();
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < P && r < plan[1 + E + plan[0]]) inv[plan[2 + 2 * E + r]] = r;  // (a row past the routed pairs is none)
}
extern "C" __global__ void moe_wsum(const bf16* rows, const int* inv, const long long* ids, const float* wts, bf16* y, int k, int H, int E) {
    waits_first();
    const int t = blockIdx.x, c = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (c >= H) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < k; j++) {
        const long long e = ids[(size_t)t * k + j];
        if (e < 0 || e >= E) continue;
        const float w = wts[(size_t)t * k + j];
        const uint4 v = *(const uint4*)(rows + (size_t)inv[t * k + j] * H + c);
        const bf16* b = (const bf16*)&v;
#pragma unroll
        for (int i = 0; i < 8; i++) acc[i] += w * b2f(b[i]);
    }
    uint4 o;
    bf16* ob = (bf16*)&o;
#pragma unroll
    for (int i = 0; i < 8; i++) ob[i] = f2b(acc[i]);
    *(uint4*)(y + (size_t)t * H + c) = o;
}

// Each token's weighted sum of experts whose outputs are each normed by a weight of their own (Ergo's `post_expert_norm`; src/moe.rs `forward_out_normed`): pair j's row of
// `rows` [P, L] (its second product, unweighted, at row inv[t k + j]) RMS-normed in fp32, times its expert's own weights (`w` fp32 [E, L], the row of ids[t k + j]) and rounded to
// bf16, then times its weight wts[t k + j]; the pairs added in fp32 in the order of the token's choices and rounded once into out [T, L]. A pair whose expert is past E adds nothing.
// Block a token, 256 threads (L up to 256 x 32).
extern "C" __global__ void __launch_bounds__(256) moe_out_norm_sum(const bf16* rows, const int* inv, const long long* ids, const float* wts, const float* w, bf16* out, int k, int L, int E, float eps) {
    waits_first();
    const int t = blockIdx.x;
    float acc[32];
#pragma unroll
    for (int j = 0; j < 32; j++) acc[j] = 0.f;
    for (int c = 0; c < k; c++) {
        const long long e = ids[(size_t)t * k + c];
        if (e < 0 || e >= E) continue;
        const bf16* xr = rows + (size_t)inv[t * k + c] * L;
        const float* wr = w + (size_t)e * L;
        float v[32], ss = 0.f;
#pragma unroll
        for (int j = 0; j < 32; j++) {
            const int i = threadIdx.x + j * 256;
            v[j] = i < L ? b2f(xr[i]) : 0.f;
            ss += v[j] * v[j];
        }
        const float r = rsqrtf(block_sum(ss) / L + eps), wt = wts[(size_t)t * k + c];
#pragma unroll
        for (int j = 0; j < 32; j++) {
            const int i = threadIdx.x + j * 256;
            if (i < L) acc[j] += b2f(f2b(v[j] * r * wr[i])) * wt;
        }
    }
#pragma unroll
    for (int j = 0; j < 32; j++) {
        const int i = threadIdx.x + j * 256;
        if (i < L) out[(size_t)t * L + i] = f2b(acc[j]);
    }
}

// ---- the expert cache planned on the GPU (src/devplan.rs, `DevPlan`): a decode call's choices looked up in its layer's table of places, each miss either copied into a place or sent to
// the host's thread, so that no host waits inside a call and a step of such calls is one graph. One block: the tables in shared memory while the first thread decides, then written back.
// A layer's table: place_of [experts] int, expert_of [slots] int, last [slots] uint (the step a place was last used in), hostlast [experts] uint (the step the host last computed an expert), refb [slots]
// uchar; meta [16] uint: 0 step, 1 hand, 2 experts asked for, 3 found, 4 copied, 5 the host's experts, 6 the host's pairs, 7 promoted (counted over the calls), 8 this call's copies, 9 its promotions,
// 10 its host pairs, 11 its request's number (0: none). params [8] words: the times of a copy, of the host's call's fixed part, of a miss's first row and of each further row (float, microseconds: the
// store's `Costs`), the mode (0 copy, 1 cpu, 2 split, 3 auto), the window, the most promotions a call. The misses are copied as the store's `plan` copies them: the ones with the most pairs (the hot ones first
// among equals), as many as make the longer of the copies and the host's pairs shortest (auto; split: the two the same), within the places the call's hits leave; a hot miss (the host computed it within
// `window` calls before) that stays the host's is promoted (a place found for it, filled behind the call's products) while the copies so far leave the host's time room for its copy.
// The request (mapped host memory the host's thread reads, src/devplan.rs `DevMail`): words 0 its number (written last), 1 the layer, 2 tokens, 3 pairs, 4 z's width, 5 choices a token, 6 whether the
// host answers each pair's row (`rows`: the layer's sum adds each pair's own row, xp_rows) or each token's sum (xp_take); from word XP_HDR the host's pairs (expert, the pair's number in the call (its token
// that over the choices a token), weight's bits), `max_pairs` of room; after them the tokens' rows of z (bf16 [tokens, width]).
#define XP_MAX 1024
#define XP_HDR 16
#define XP_CMAX 2048

// A place for expert e: the first the clock hand comes to that no choice of this step uses and that was not used since the hand last passed it (its reference cleared as it passes); -1 where none is.
__device__ __forceinline__ int xp_place(int* sp, int* se, unsigned* sl, unsigned char* sr, int slots, unsigned* hand, unsigned step, int e) {
    for (int guard = 0; guard < 2 * slots + 2; guard++) {
        const int c = (int)*hand;
        *hand = *hand + 1 == (unsigned)slots ? 0 : *hand + 1;
        if (sl[c] == step) continue;
        if (sr[c]) {
            sr[c] = 0;
            continue;
        }
        const int old = se[c];
        if (old >= 0) sp[old] = -1;
        se[c] = e;
        sp[e] = c;
        sl[c] = step;
        sr[c] = 1;
        return c;
    }
    return -1;
}

extern "C" __global__ void __launch_bounds__(256) xp_plan(const long long* ids, const float* wts, const bf16* z, int tokens, int k, int width, int* place_of, int* expert_of, unsigned* last,
                                                          unsigned* hostlast, unsigned char* refb, unsigned* meta, const unsigned* params, int experts, int slots, long long* way, int2* fills,
                                                          int2* promos, unsigned* mail, unsigned* seq, int layer, int max_pairs, int rows) {
    __shared__ int sp[XP_MAX];
    __shared__ int se[XP_MAX];
    __shared__ unsigned sl[XP_MAX];
    __shared__ unsigned char sr[XP_MAX];
    __shared__ unsigned short cnt[XP_MAX];
    // (each expert's state this call: 0 not asked for, 1 found, 2 copied, 3 the host's, 4 a miss, 5 a miss counted)
    __shared__ unsigned char st[XP_MAX];
    // (the misses by their pairs, and the hot ones among them)
    __shared__ unsigned short nb[XP_CMAX + 1];
    __shared__ unsigned short nhot[XP_CMAX + 1];
    __shared__ int nh_s;
    const int pairs = tokens * k;
    for (int i = threadIdx.x; i < experts; i += blockDim.x) {
        sp[i] = place_of[i];
        cnt[i] = 0;
        st[i] = 0;
    }
    for (int i = threadIdx.x; i < slots; i += blockDim.x) {
        se[i] = expert_of[i];
        sl[i] = last[i];
        sr[i] = refb[i];
    }
    for (int i = threadIdx.x; i <= XP_CMAX; i += blockDim.x) {
        nb[i] = 0;
        nhot[i] = 0;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned step = meta[0] + 1;
        const float cp = __uint_as_float(params[0]), fx = __uint_as_float(params[1]), pr = __uint_as_float(params[2]), rw = __uint_as_float(params[3]);
        const int mode = (int)params[4], window = (int)params[5], max_promote = (int)params[6];
        unsigned hand = meta[1], reads = 0, hits = 0, nf = 0, np = 0, hx = 0, nh = 0;
        for (int p = 0; p < pairs; p++) {
            const long long e = ids[p];
            if (e >= experts) {
                DEV_SAY("xp_plan: choice %lld of %d experts\n", e, experts);
                __trap();
            }
            if (e >= 0) cnt[e]++;
        }
        // the experts in places, in the order the choices name them
        for (int p = 0; p < pairs; p++) {
            const long long e = ids[p];
            if (e < 0 || st[e]) continue;
            reads++;
            const int q = sp[e];
            if (q >= 0) {
                st[e] = 1;
                hits++;
                sl[q] = step;
                sr[q] = 1;
            } else {
                st[e] = 4;
            }
        }
        // the misses by their pairs, the host's time for all of them
        unsigned nmiss = 0;
        int cmax = 0;
        float left = 0.f;
        for (int p = 0; p < pairs; p++) {
            const long long e = ids[p];
            if (e < 0 || st[e] != 4) continue;
            st[e] = 5;
            const int c = min((int)cnt[e], XP_CMAX);
            nb[c]++;
            if (hostlast[e] && step - hostlast[e] <= (unsigned)window) nhot[c]++;
            nmiss++;
            cmax = max(cmax, c);
            left += pr + rw * (float)(c - 1);
        }
        // how many to copy: the misses with the most pairs first, as many as the mode's score is best for (the store's `plan`); copied: more pairs than `cstar`, or `cstar` and among its first `mstar`
        const unsigned room = (unsigned)slots - hits;
        int cstar = XP_CMAX + 1, mstar = 0;
        float copying = 0.f, computing = nmiss ? fx + left : 0.f;
        if (mode == 0) {
            cstar = 0;
        } else if (mode != 1 && nmiss) {
            float best = mode == 2 ? fabsf(0.f - computing) : computing;
            unsigned taken = 0, kept = nmiss;
            float l = left;
            for (int c = cmax; c >= 1 && taken < room; c--) {
                for (int j = 0; j < (int)nb[c] && taken < room; j++) {
                    taken++;
                    kept--;
                    l -= pr + rw * (float)(c - 1);
                    const float cpy = cp * (float)taken, cmp = kept ? fx + l : 0.f;
                    const float now = mode == 2 ? fabsf(cpy - cmp) : fmaxf(cpy, cmp);
                    if (now < best - 1e-3f) {
                        best = now;
                        cstar = c;
                        mstar = j + 1;
                        copying = cpy;
                        computing = cmp;
                    }
                }
            }
        }
        // (promotions while the host's time leaves room for their copies beside the call's)
        const int np_max = mode == 0 ? 0 : min(max_promote, computing > copying && cp > 0.f ? (int)((computing - copying) / cp) : 0);
        int hot_left = cstar <= XP_CMAX ? min(mstar, (int)nhot[cstar]) : 0;
        int cold_left = cstar <= XP_CMAX ? mstar - hot_left : 0;
        for (int p = 0; p < pairs; p++) {
            const long long e = ids[p];
            if (e < 0 || st[e] != 5) continue;
            const int c = min((int)cnt[e], XP_CMAX);
            const bool hot = hostlast[e] && step - hostlast[e] <= (unsigned)window;
            bool want = mode == 0 || c > cstar;
            if (!want && c == cstar) {
                int& n = hot ? hot_left : cold_left;
                if (n > 0) {
                    n--;
                    want = true;
                }
            }
            const int q = want ? xp_place(sp, se, sl, sr, slots, &hand, step, (int)e) : -1;
            if (q >= 0) {
                st[e] = 2;
                fills[nf++] = make_int2((int)e, q);
                continue;
            }
            st[e] = 3;
            hx++;
            if (hot && (int)np < np_max) {
                const int qp = xp_place(sp, se, sl, sr, slots, &hand, step, (int)e);
                if (qp >= 0) promos[np++] = make_int2((int)e, qp);
            }
            hostlast[e] = step;
        }
        volatile unsigned* m = mail;
        for (int p = 0; p < pairs; p++) {
            const long long e = ids[p];
            if (e < 0 || st[e] != 3) continue;
            if ((int)nh >= max_pairs) {
                DEV_SAY("xp_plan: more than %d pairs for the host\n", max_pairs);
                __trap();
            }
            m[XP_HDR + 3 * nh] = (unsigned)e;
            m[XP_HDR + 3 * nh + 1] = (unsigned)p;
            m[XP_HDR + 3 * nh + 2] = __float_as_uint(wts[p]);
            nh++;
        }
        meta[0] = step;
        meta[1] = hand;
        meta[2] += reads;
        meta[3] += hits;
        meta[4] += nf;
        meta[5] += hx;
        meta[6] += nh;
        meta[7] += np;
        meta[8] = nf;
        meta[9] = np;
        meta[10] = nh;
        nh_s = (int)nh;
    }
    __syncthreads();
    // each pair's place (-1: the host's, or no expert); the tables back to the layer's
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const long long e = ids[p];
        way[p] = (e >= 0 && (st[e] == 1 || st[e] == 2)) ? (long long)sp[e] : -1;
    }
    for (int i = threadIdx.x; i < experts; i += blockDim.x) place_of[i] = sp[i];
    for (int i = threadIdx.x; i < slots; i += blockDim.x) {
        expert_of[i] = se[i];
        last[i] = sl[i];
        refb[i] = sr[i];
    }
    // the request: the tokens' rows of z beside the pairs (16 bytes at a time where they are aligned), every thread's writes seen before its number
    const int nh = nh_s;
    if (nh > 0) {
        unsigned* zm = mail + XP_HDR + 3 * max_pairs;
        const long long n = (long long)tokens * width;
        if (n % 8 == 0 && (uintptr_t)z % 16 == 0 && (uintptr_t)zm % 16 == 0) {
            volatile uint4* d = (volatile uint4*)zm;
            const uint4* s = (const uint4*)z;
            for (long long i = threadIdx.x; i < n / 8; i += blockDim.x) {
                const uint4 v = s[i];
                d[i].x = v.x;
                d[i].y = v.y;
                d[i].z = v.z;
                d[i].w = v.w;
            }
        } else {
            volatile unsigned short* d = (volatile unsigned short*)zm;
            const unsigned short* s = (const unsigned short*)z;
            for (long long i = threadIdx.x; i < n; i += blockDim.x) d[i] = s[i];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        if (nh > 0) {
            volatile unsigned* m = mail;
            m[1] = (unsigned)layer;
            m[2] = (unsigned)tokens;
            m[3] = (unsigned)nh;
            m[4] = (unsigned)width;
            m[5] = (unsigned)k;
            m[6] = (unsigned)(rows != 0);
            __threadfence_system();
            const unsigned s = *seq + 1 ? *seq + 1 : 1;  // (0 is no request)
            *seq = s;
            m[0] = s;
            __threadfence_system();
            meta[11] = s;
        } else {
            meta[11] = 0;
        }
    }
}

// The copies of a plan's list (fills or promotions: (expert, place); `meta[at]` of them): each of the layer's `nreg` regions (u64s: host base, an expert's bytes, place base, a place's bytes; each a multiple of
// 16) read from the host tier through its mapped address into the expert's place. Grid: (blocks a copy, the most copies a list holds); a block past the list's copies does nothing.
extern "C" __global__ void __launch_bounds__(256) xp_fill(const int2* list, const unsigned* meta, int at, const unsigned long long* reg, int nreg) {
    const int f = blockIdx.y;
    if (f >= (int)meta[at]) return;
    const int2 x = list[f];
    const unsigned long long step = (unsigned long long)gridDim.x * blockDim.x;
    for (int r = 0; r < nreg; r++) {
        const unsigned long long* g = reg + 4 * r;
        const uint4* s4 = reinterpret_cast<const uint4*>(g[0] + (unsigned long long)x.x * g[1]);
        uint4* d4 = reinterpret_cast<uint4*>(g[2] + (unsigned long long)x.y * g[3]);
        const unsigned long long n = g[1] / 16;
        unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        // (four reads in flight a thread before their writes: the link's latency is hidden by many)
        for (; i + 3 * step < n; i += 4 * step) {
            const uint4 a = s4[i], b = s4[i + step], c = s4[i + 2 * step], d = s4[i + 3 * step];
            d4[i] = a;
            d4[i + step] = b;
            d4[i + 2 * step] = c;
            d4[i + 3 * step] = d;
        }
        for (; i < n; i += step) d4[i] = s4[i];
    }
}

// A call's host pairs waited for on the GPU: its request's number (meta[11]; 0: none) read back in the answer's first word (mapped host memory the host's thread writes), the second word 0 (else the
// host's pairs failed: trapped, which the engine reports); at most `limit` of the GPU's clock cycles, then trapped. One thread.
extern "C" __global__ void xp_wait(const unsigned* meta, const unsigned* ans, long long limit) {
    if (threadIdx.x || blockIdx.x) return;
    const unsigned s = meta[11];
    if (!s) return;
    volatile const unsigned* a = ans;
    const long long t0 = clock64();
    while (a[0] != s) {
        if (clock64() - t0 > limit) {
            DEV_SAY("xp_wait: no answer to request %u (the host's last %u)\n", s, a[0]);
            __trap();
        }
    }
    __threadfence_system();
    if (a[1]) {
        DEV_SAY("xp_wait: the host's pairs of request %u failed\n", s);
        __trap();
    }
}

// The host's sums (fp32 [n], the answer's after its 16 words) into `out` on the GPU, zeros where the call sent the host nothing: what the experts' sum adds.
extern "C" __global__ void xp_take(const unsigned* meta, const float* sums, float* out, long long n) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = meta[11] ? ((volatile const float*)sums)[i] : 0.f;
}

// The host's rows of a call's pairs (the answer's after its 16 words: fp32 [its pairs, width], in the request's order) each into its pair's row of the workspace ws [pairs, width], where the second
// product keeps the GPU's pairs' weighted rows, and each such pair named in `way` by its expert (ids'), so that the sum adds every pair's own row in the order of its choices, rounded once
// (moe_sum_host with no host sums): the store's host path's join (src/offload.rs `send_host`), whichever computed a pair. Grid: (blocks a row, the call's pairs); a block past this call's host
// pairs (meta[10]), or of a call that sent the host none (meta[11] 0), does nothing.
extern "C" __global__ void __launch_bounds__(256) xp_rows(const unsigned* meta, const unsigned* mail, const float* sums, float* ws, long long* way, const long long* ids, int width) {
    const int i = blockIdx.y;
    if (!meta[11] || i >= (int)meta[10]) return;
    const long long p = (long long)((volatile const unsigned*)mail)[XP_HDR + 3 * i + 1];
    const volatile float* src = sums + (long long)i * width;
    float* dst = ws + p * width;
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < width; c += gridDim.x * blockDim.x) dst[c] = src[c];
    if (blockIdx.x == 0 && threadIdx.x == 0) way[p] = ids[p];
}
