// The delta rule with a decay for each key channel (Kimi delta attention) of a prompt's rows in two passes, for every family with the kind (after delta.cu, the same for a decay a head, and glm.cu, whose one
// pass over chunks of 32 tokens it stands beside).
//
// Written after vLLM's chunk_kda (vllm/models/glm5next/nvidia/ops/third_party/kda/kernels.py; Apache License 2.0; Copyright contributors to the vLLM project), whose code is taken from
// flash-linear-attention (MIT License; Copyright (c) 2023-2025, Songlin Yang, Yu Zhang). Taken from there: chunks of 64 tokens; the chunk's two matrices of products between its tokens in blocks of 16 by 16, the
// decay between two tokens split at the first token of the later block, so that each part is a factor of one side and the sum over the channels is a product of two matrices; the keys times their decay from
// the chunk's start and to its end made before the pass that has the state. Changed: the two matrices, their inverse and the outputs' matrix are made by one block a chunk and head, the tokens of one block of 16
// among them too (the decay's bound of 5 a token keeps the factors within fp32's range there); the pass with the state makes the outputs as well, so that no state is kept a chunk; and every factor of a
// sum that is rounded to bf16 for the tensor cores is a pair (high, low: x - high), its products the three of the pairs' parts that matter, so that the sums are about fp32's.
//
// Within a chunk, with G the channels' cumulative log-decays, S0 the state at its start and every row past the prompt's last zeros (glm_kda_chunk's rule and letters): L[t][s] = beta_t sum_i k_t[i] k_s[i]
// exp(G_t[i] - G_s[i]) (s < t), P[t][s] the same of q_t without beta (s <= t), T' = (I + L)^-1 diag(beta), M = P T', K1 = k exp(G), Q1 = q exp(G), K2 = k exp(G_last - G), R = V - K1 S0, U = T' R, the
// outputs Q1 S0 + M R (times 128^-0.5) and the state exp(G_last) S0 + K2^T U.
//
// What the first pass leaves of a chunk and head, at ws + (c H + h) KD_ROOM: K1, Q1 and K2 bf16 [64, 128], T' and M [64, 64], each its high and its low parts, then exp(G_last) fp32 [128].
#define KD_C 64
#define KD_GS 129  // a token's decays in shared memory: 128 floats and one more
#define KD_LS 68   // a row of L, P or T': 64 floats and four more (16-byte rows: the substitution reads four at once)
#define KD_WIDE (KD_C * 128)
#define KD_SIDE (KD_C * KD_C)
#define KD_ROOM ((6 * KD_WIDE + 4 * KD_SIDE) * 2 + 512)  // bytes (131,584)
#define KD_PREP_SMEM (KD_WIDE * 4 + KD_C * KD_GS * 4 + 2 * KD_C * KD_LS * 4)  // bytes of dynamic shared memory (100,608)
#define KD_SCAN_SMEM ((6 * KD_WIDE + 4 * KD_SIDE + 2 * 128 * 32 + 4 * KD_C * 32) * 2 + 512)  // (164,352)
static_assert(KD_ROOM == 131584 && KD_PREP_SMEM == 100608 && KD_SCAN_SMEM == 164352, "the loader has the same constants");

// The first pass: a block a chunk and head (grid chunks x H), 256 threads. The arguments are glm_kda_chunk's, their rows from the first chunk's on; ws the room above.
extern "C" __global__ void __launch_bounds__(256, 1) kda_prep(const bf16* __restrict__ xc, const bf16* __restrict__ fg, const float* __restrict__ dtb, const float* __restrict__ alog, const bf16* __restrict__ bb, bf16* __restrict__ ws,
                                                              int n, int H, float bound) {
    waits_first();
    extern __shared__ __align__(128) float kd_pm[];
    __shared__ float nq[KD_C], nk[KD_C], Bt[KD_C];  // the reciprocals of the queries' and keys' norms, the betas
    bf16* const Rq = reinterpret_cast<bf16*>(kd_pm);  // the raw queries and keys [64][128]
    bf16* const Rk = Rq + KD_WIDE;
    float* const Tp = kd_pm;  // T' [64][KD_LS], in their place once they are read
    float* const G = kd_pm + KD_WIDE;
    float* const L = G + KD_C * KD_GS;
    float* const P = L + KD_C * KD_LS;
    const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, qd = H * GM_D, t0 = c * KD_C, tc = min(KD_C, n - t0);
    bf16* const K1 = ws + ((size_t)c * H + h) * (KD_ROOM / 2);
    bf16* const Q1 = K1 + 2 * KD_WIDE;
    bf16* const K2 = Q1 + 2 * KD_WIDE;
    bf16* const Tg = K2 + 2 * KD_WIDE;
    bf16* const Mg = Tg + 2 * KD_SIDE;
    float* const el = reinterpret_cast<float*>(Mg + 2 * KD_SIDE);
    for (int e = tid; e < KD_C * 16; e += 256) {
        const int t = e >> 4, ch = e & 15;
        const bf16* x = xc + (size_t)(t0 + (t < tc ? t : 0)) * 3 * qd + h * GM_D + ch * 8;
        cp16(s_addr(Rq + t * 128 + ch * 8), x, t < tc);
        cp16(s_addr(Rk + t * 128 + ch * 8), x + qd, t < tc);
    }
    cp_commit();
    // the decays summed over the chunk's tokens: a thread a channel and half of them, then the second half goes on from the first's end
    {
        const int i = tid & 127, half = tid >> 7;
        const float Ah = expf(alog[h]), db = dtb[h * GM_D + i];
        float a = 0.f;
        for (int t = 32 * half; t < 32 * half + 32; t++) {
            if (t < tc) a += kda_gate(bound, Ah, b2f(fg[(size_t)(t0 + t) * qd + h * GM_D + i]) + db);
            G[t * KD_GS + i] = a;
        }
        __syncthreads();
        if (half) {
            const float before = G[31 * KD_GS + i];
#pragma unroll
            for (int t = 32; t < 64; t++) G[t * KD_GS + i] += before;
        }
    }
    if (tid < KD_C) Bt[tid] = tid < tc ? b2f(f2b(gm_sig(b2f(bb[(size_t)(t0 + tid) * H + h])))) : 0.f;
    cp_wait<0>();
    __syncthreads();
    for (int t = warp; t < KD_C; t += 8) {
        float sq = 0.f, sk = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const float qv = b2f(Rq[t * 128 + lane + 32 * e]), kv = b2f(Rk[t * 128 + lane + 32 * e]);
            sq += qv * qv;
            sk += kv * kv;
        }
        sq = rsqrtf(warp_sum(sq) + 1e-6f), sk = rsqrtf(warp_sum(sk) + 1e-6f);
        if (lane == 0) nq[t] = sq, nk[t] = sk;
    }
    __syncthreads();
    // L and P: warp w the 16 rows from r0 = 16 (w % 4) on by the tiles of 8 columns w / 4, w / 4 + 2, ... up to them. The rows' factors are k or q times exp(G_t - G_r0) and the columns' k exp(G_r0 - G_s), both in pairs, made in
    // registers where the tensor cores want them. (A column of the rows' own 16 is multiplied by up to exp(75), and the row by as little: a product of two channels is the decay between the two tokens, which
    // is at most 1. A column past its row is not of the rule: its values are left out.)
    {
        const int g = lane >> 2, t4 = lane & 3, r0 = (warp & 3) * 16, first = warp >> 2, ta = r0 + g, tb = ta + 8;
        float l[4][4], p[4][4];
#pragma unroll
        for (int j = 0; j < 4; j++) l[j][0] = l[j][1] = l[j][2] = l[j][3] = p[j][0] = p[j][1] = p[j][2] = p[j][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int i0 = 16 * ks + 2 * t4, ch[4] = {i0, i0 + 1, i0 + 8, i0 + 9};
            float ref[4], ka[4], kb[4], qa[4], qb[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                ref[e] = G[r0 * KD_GS + ch[e]];
                const float fa = expf(G[ta * KD_GS + ch[e]] - ref[e]), fb = expf(G[tb * KD_GS + ch[e]] - ref[e]);
                ka[e] = b2f(Rk[ta * 128 + ch[e]]) * nk[ta] * fa, kb[e] = b2f(Rk[tb * 128 + ch[e]]) * nk[tb] * fb;
                qa[e] = b2f(Rq[ta * 128 + ch[e]]) * nq[ta] * fa, qb[e] = b2f(Rq[tb * 128 + ch[e]]) * nq[tb] * fb;
            }
            uint32_t kh[4], kl[4], qh[4], ql[4];
#pragma unroll
            for (int e = 0; e < 2; e++) {
                split_bf16(ka[2 * e], ka[2 * e + 1], kh[2 * e], kl[2 * e]);
                split_bf16(kb[2 * e], kb[2 * e + 1], kh[2 * e + 1], kl[2 * e + 1]);
                split_bf16(qa[2 * e], qa[2 * e + 1], qh[2 * e], ql[2 * e]);
                split_bf16(qb[2 * e], qb[2 * e + 1], qh[2 * e + 1], ql[2 * e + 1]);
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int s = 8 * (first + 2 * j) + g;
                if (first + 2 * j > r0 / 8 + 1) break;
                float v[4];
#pragma unroll
                for (int e = 0; e < 4; e++) v[e] = b2f(Rk[s * 128 + ch[e]]) * nk[s] * expf(ref[e] - G[s * KD_GS + ch[e]]);
                uint32_t h0, l0, h1, l1;
                split_bf16(v[0], v[1], h0, l0);
                split_bf16(v[2], v[3], h1, l1);
                mma16816(l[j], kl, h0, h1);
                mma16816(p[j], ql, h0, h1);
                mma16816(l[j], kh, l0, l1);
                mma16816(p[j], qh, l0, l1);
                mma16816(l[j], kh, h0, h1);
                mma16816(p[j], qh, h0, h1);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int t = e < 2 ? ta : tb, s = 8 * (first + 2 * j) + 2 * t4 + (e & 1);
                L[t * KD_LS + s] = s < t ? Bt[t] * l[j][e] : 0.f;
                P[t * KD_LS + s] = s <= t ? p[j][e] : 0.f;
            }
    }
    // K1, Q1 and K2, two channels at a time
    for (int e = tid; e < KD_C * 64; e += 256) {
        const int t = e >> 6, i = 2 * (e & 63);
        float k1[2], q1[2], k2[2];
#pragma unroll
        for (int d = 0; d < 2; d++) {
            const float gt = G[t * KD_GS + i + d], f = expf(gt), kv = b2f(Rk[t * 128 + i + d]) * nk[t];
            k1[d] = kv * f;
            q1[d] = b2f(Rq[t * 128 + i + d]) * nq[t] * f;
            k2[d] = kv * expf(G[63 * KD_GS + i + d] - gt);
        }
        const auto put = [&](bf16* to, const float* x) {
            uint32_t hi, lo;
            split_bf16(x[0], x[1], hi, lo);
            *reinterpret_cast<uint32_t*>(to + t * 128 + i) = hi;
            *reinterpret_cast<uint32_t*>(to + KD_WIDE + t * 128 + i) = lo;
        };
        put(K1, k1);
        put(Q1, q1);
        put(K2, k2);
    }
    if (tid < 128) el[tid] = expf(G[63 * KD_GS + tid]);
    __syncthreads();  // (every thread is done with the raw queries and keys, whose room T' takes)
    // T = (I + L)^-1 by forward substitution, a thread a column j (threads 0-63): T[t][j] = [t == j] - sum over u < t of L[t][u] T[u][j]; T' = T diag(beta)
    if (tid < KD_C) {
        const int j = tid;
        float x[KD_C];
#pragma unroll
        for (int t = 0; t < KD_C; t++) {
            float a = t == j ? 1.f : 0.f;
#pragma unroll
            for (int u = 0; u < t; u += 4) {
                const float4 v = *reinterpret_cast<const float4*>(L + t * KD_LS + u);
                a = fmaf(-v.x, x[u], a);
                if (u + 1 < t) a = fmaf(-v.y, x[u + 1], a);
                if (u + 2 < t) a = fmaf(-v.z, x[u + 2], a);
                if (u + 3 < t) a = fmaf(-v.w, x[u + 3], a);
            }
            x[t] = a;
            const float tp = a * Bt[j];
            Tp[t * KD_LS + j] = tp;
            const bf16 hi = f2b(tp);
            Tg[t * KD_C + j] = hi;
            Tg[KD_SIDE + t * KD_C + j] = f2b(tp - b2f(hi));
        }
    }
    __syncthreads();
    // M = P T' (lower triangular as both)
    {
        const int ty = tid >> 4, tx = tid & 15;
        float m[4][4] = {};
        for (int s = 0; s < KD_C; s++) {
            float pa[4], tb[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                pa[r] = P[(ty + 16 * r) * KD_LS + s];
                tb[r] = Tp[s * KD_LS + tx + 16 * r];
            }
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int k = 0; k < 4; k++) m[r][k] = fmaf(pa[r], tb[k], m[r][k]);
        }
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const bf16 hi = f2b(m[r][k]);
                bf16* to = Mg + (ty + 16 * r) * KD_C + tx + 16 * k;
                to[0] = hi;
                to[KD_SIDE] = f2b(m[r][k] - b2f(hi));
            }
    }
}

// c += a b of two pairs of bf16 values: low by high, high by low, high by high (low by low is past fp32's last bit)
__device__ __forceinline__ void mma_pairs(float (&c)[4], const uint32_t (&ah)[4], const uint32_t (&al)[4], const uint32_t* bh, const uint32_t* bl) {
    mma16816(c, al, bh[0], bh[1]);
    mma16816(c, ah, bl[0], bl[1]);
    mma16816(c, ah, bh[0], bh[1]);
}

// The second pass, over the chunks of the n rows in order with the state, on the tensor cores: a block a head's 32 value columns (grid H x 4), 8 warps. A chunk, as gdn_scan's (delta.cu; warp w the chunk's rows 16
// (w % 4) by columns 16 (w / 4) in (a) and (b)): (a) K1 S0 and Q1 S0, and R = V - K1 S0; (b) U = T' R and the outputs Q1 S0 + M R; (c) the state exp(G_last) S0 + K2^T U (a warp 16 of its 128 rows by the 32
// columns). The state stays in the warps' accumulators, fp32, from the first chunk to the last, with its pair in shared memory. A part's matrices for the next chunk are asked for as soon as every warp is done
// with this chunk's, two parts before they are read: at any time one group of copies is being waited for and one is on its way.
extern "C" __global__ void __launch_bounds__(256, 1) kda_scan(const bf16* __restrict__ ws, const bf16* __restrict__ xc, float* __restrict__ state, bf16* __restrict__ core, int n, int H) {
    waits_first();
    extern __shared__ __align__(128) bf16 kd_sm[];
    bf16* const K1 = kd_sm;            // [2][64][128] (swz): the high parts, then the low
    bf16* const Q1 = K1 + 2 * KD_WIDE;
    bf16* const K2 = Q1 + 2 * KD_WIDE;
    bf16* const Tm = K2 + 2 * KD_WIDE;  // T' [2][64][64] (sw64)
    bf16* const Mm = Tm + 2 * KD_SIDE;  // M
    bf16* const Sm = Mm + 2 * KD_SIDE;  // S0 [2][128][32] (sw32)
    bf16* const Rm = Sm + 2 * 128 * 32;  // R [2][64][32] (sw32)
    bf16* const Um = Rm + 2 * KD_C * 32;  // U
    float* const el = reinterpret_cast<float*>(Um + 2 * KD_C * 32);  // exp(G_last) [128]
    constexpr int SL = 128 * 32, RL = KD_C * 32;  // from a high part of S0, R or U to its low one
    const int h = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qd = H * GM_D, mi = lane >> 3, r8 = lane & 7, g4 = lane >> 2, c4 = lane & 3, r0 = (warp & 3) * 16, nh = warp >> 2, i0 = 16 * warp;
    const int chunks = (n + KD_C - 1) / KD_C;
    const auto room = [&](int c) { return ws + ((size_t)c * H + h) * (KD_ROOM / 2); };
    const auto wide = [&](bf16* to, const bf16* from) {
#pragma unroll
        for (int e = tid; e < 2 * KD_C * 16; e += 256) cp16(s_addr(to + (e >> 10) * KD_WIDE + swz((e >> 4) & 63, e & 15)), from + e * 8, true);
    };
    const auto side = [&](bf16* to, const bf16* from) {
#pragma unroll
        for (int e = tid; e < 2 * KD_C * 8; e += 256) cp16(s_addr(to + (e >> 9) * KD_SIDE + sw64((e >> 3) & 63, e & 7)), from + e * 8, true);
    };
    // the groups of copies, always in this order: a chunk's part (a), its (b), its (c)
    const auto ask_a = [&](int c) {
        if (c < chunks) {
            wide(K1, room(c));
            wide(Q1, room(c) + 2 * KD_WIDE);
        }
        cp_commit();
    };
    const auto ask_b = [&](int c) {
        if (c < chunks) {
            side(Tm, room(c) + 6 * KD_WIDE);
            side(Mm, room(c) + 6 * KD_WIDE + 2 * KD_SIDE);
        }
        cp_commit();
    };
    const auto ask_c = [&](int c) {
        wide(K2, room(c) + 4 * KD_WIDE);
        if (tid < 32) cp16(s_addr(el + 4 * tid), room(c) + 6 * KD_WIDE + 4 * KD_SIDE + 8 * tid, true);
        cp_commit();
    };
    // a warp's region of V: rows r0 + g4 (+ 8), columns 16 nh + 8 j + 2 c4 (+ 1) of the block's 32
    uint32_t vr[2][2];
    const auto ask_v = [&](int c) {
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int t = c * KD_C + r0 + g4 + 8 * hf;
            const bf16* from = xc + (size_t)min(t, n - 1) * 3 * qd + 2 * qd + h * GM_D + cb * 32 + 16 * nh + 2 * c4;
#pragma unroll
            for (int j = 0; j < 2; j++) vr[hf][j] = t < n ? *reinterpret_cast<const uint32_t*>(from + 8 * j) : 0u;
        }
    };
    ask_a(0);
    ask_b(0);
    ask_v(0);
    // the state: warp w's rows 16 w + g4 (+ 8), columns 8 j + 2 c4 (+ 1) of the block's 32
    float* const st = state + (size_t)h * GM_D * GM_D + cb * 32;
    float sa[4][4];
    const auto put_s = [&]() {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int o = sw32(i0 + g4 + 8 * hf, j) + 2 * c4;
                split_bf16(sa[j][2 * hf], sa[j][2 * hf + 1], *reinterpret_cast<uint32_t*>(Sm + o), *reinterpret_cast<uint32_t*>(Sm + SL + o));
            }
    };
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const float2 v = *reinterpret_cast<const float2*>(st + (size_t)(i0 + g4 + 8 * hf) * GM_D + 8 * j + 2 * c4);
            sa[j][2 * hf] = v.x;
            sa[j][2 * hf + 1] = v.y;
        }
    put_s();
    for (int c = 0; c < chunks; c++) {
        const int tc = min(KD_C, n - c * KD_C);
        cp_wait<1>();     // (this chunk's (a); its (b) may still be on its way)
        __syncthreads();  // (the state's pair is in, and every warp is done with the last chunk's K2)
        ask_c(c);
        // (a)
        float ks_[2][4], qs[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) ks_[j][e] = qs[j][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            const int at = swz(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1)), o = sw32(ks * 16 + (mi & 1) * 8 + r8, nh * 2 + (mi >> 1));
            uint32_t kh[4], kl[4], qh[4], ql[4], bh[4], bl[4];
            ldsm4(kh, s_addr(K1 + at));
            ldsm4(kl, s_addr(K1 + KD_WIDE + at));
            ldsm4(qh, s_addr(Q1 + at));
            ldsm4(ql, s_addr(Q1 + KD_WIDE + at));
            ldsm4t(bh, s_addr(Sm + o));
            ldsm4t(bl, s_addr(Sm + SL + o));
#pragma unroll
            for (int j = 0; j < 2; j++) {
                mma_pairs(ks_[j], kh, kl, bh + 2 * j, bl + 2 * j);
                mma_pairs(qs[j], qh, ql, bh + 2 * j, bl + 2 * j);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; hf++)
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const float2 v = bf2(vr[hf][j]);
                const int o = sw32(r0 + g4 + 8 * hf, nh * 2 + j) + 2 * c4;
                split_bf16(v.x - ks_[j][2 * hf], v.y - ks_[j][2 * hf + 1], *reinterpret_cast<uint32_t*>(Rm + o), *reinterpret_cast<uint32_t*>(Rm + RL + o));
            }
        cp_wait<1>();     // (the chunk's (b))
        __syncthreads();  // (R is in; every warp is done with K1 and Q1)
        ask_a(c + 1);
        if (c + 1 < chunks) ask_v(c + 1);
        // (b)
        float u[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++) u[j][0] = u[j][1] = u[j][2] = u[j][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const int at = sw64(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1)), o = sw32(ks * 16 + (mi & 1) * 8 + r8, nh * 2 + (mi >> 1));
            uint32_t th[4], tl[4], mh[4], ml[4], bh[4], bl[4];
            ldsm4(th, s_addr(Tm + at));
            ldsm4(tl, s_addr(Tm + KD_SIDE + at));
            ldsm4(mh, s_addr(Mm + at));
            ldsm4(ml, s_addr(Mm + KD_SIDE + at));
            ldsm4t(bh, s_addr(Rm + o));
            ldsm4t(bl, s_addr(Rm + RL + o));
#pragma unroll
            for (int j = 0; j < 2; j++) {
                mma_pairs(u[j], th, tl, bh + 2 * j, bl + 2 * j);
                mma_pairs(qs[j], mh, ml, bh + 2 * j, bl + 2 * j);
            }
        }
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int t = r0 + g4 + 8 * hf;
            if (t < tc) {
                bf16* op = core + (size_t)(c * KD_C + t) * qd + h * GM_D + cb * 32 + 16 * nh + 2 * c4;
#pragma unroll
                for (int j = 0; j < 2; j++) *reinterpret_cast<uint32_t*>(op + 8 * j) = pack_bf16(qs[j][2 * hf] * GM_QSCALE, qs[j][2 * hf + 1] * GM_QSCALE);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int o = sw32(t, nh * 2 + j) + 2 * c4;
                split_bf16(u[j][2 * hf], u[j][2 * hf + 1], *reinterpret_cast<uint32_t*>(Um + o), *reinterpret_cast<uint32_t*>(Um + RL + o));
            }
        }
        cp_wait<1>();     // (the chunk's (c))
        __syncthreads();  // (U is in; every warp is done with T', M and R)
        ask_b(c + 1);
        // (c)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const float e = el[i0 + g4 + 8 * hf];
#pragma unroll
            for (int j = 0; j < 4; j++) sa[j][2 * hf] *= e, sa[j][2 * hf + 1] *= e;
        }
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            const int at = swz(ks * 16 + (mi >> 1) * 8 + r8, (i0 >> 3) + (mi & 1));
            uint32_t ah[4], al[4];
            ldsm4t(ah, s_addr(K2 + at));
            ldsm4t(al, s_addr(K2 + KD_WIDE + at));
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t bh[4], bl[4];
                const int o = sw32(ks * 16 + (mi & 1) * 8 + r8, np * 2 + (mi >> 1));
                ldsm4t(bh, s_addr(Um + o));
                ldsm4t(bl, s_addr(Um + RL + o));
                mma_pairs(sa[2 * np], ah, al, bh, bl);
                mma_pairs(sa[2 * np + 1], ah, al, bh + 2, bl + 2);
            }
        }
        put_s();
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) *reinterpret_cast<float2*>(st + (size_t)(i0 + g4 + 8 * hf) * GM_D + 8 * j + 2 * c4) = make_float2(sa[j][2 * hf], sa[j][2 * hf + 1]);
}
