// The gated delta rule of a prompt's rows in two passes, for every family with the kind (after qwen35.cu, whose one-pass kernels it stands beside).
//
// gdn_chunk's rule (qwen35.cu: chunks of 64 tokens, the WY form) with what does not depend on the state taken out of the pass over the chunks. Within a chunk, with G the decays' cumulative sums, beta the gates,
// L[t][s] = beta_t exp(G_t - G_s) k_t . k_s (s < t) and P[t][s] = exp(G_t - G_s) q_t . k_s (s <= t), gdn_chunk's U = (I + L)^-1 diag(beta) (V - diag(exp G) K S0) is T' R with T' = (I + L)^-1 diag(beta) and the
// residual R = V - diag(exp G) K S0; its outputs O = diag(exp G) Q S0 + P U are diag(exp G) Q S0 + M R with M = P T'; the state goes on as exp(G_last) S0 + K^T diag(exp(G_last - G)) U.
// gdn_prep makes T', M and G of every chunk and value head at once, and the normed queries and keys of every chunk and key head (a block a chunk and value head; 64 by 64 matrices, a few KB each);
// gdn_scan walks the chunks with the state (a block a value head's 32 value columns) on the tensor cores: K S0, Q S0, R, T' R, M R and the state's update. The prep's sums are fp32. What feeds the state
// keeps about fp32's precision on bf16 tensor cores: S0, R, T' and U' as bf16 pairs (high, low: x - high), their products the three or two of the pairs' parts that matter (the keys are bf16 already); the
// outputs' part takes S0's and R's high parts and M bf16, as the outputs are bf16. Scratch per chunk and value head: T''s two parts and M bf16 [64, 64], G fp32 [64]; per chunk and key head: the normed queries
// and keys bf16 [64, 128].
// Both have a second form that makes the same bits (src/kern/qwen35.rs `Forms` says which runs): gdn_prep_tri leaves out the products with the zeros of the triangular matrices and has no sum wait
// for the one before it; gdn_scan_ahead has room for a third buffer of queries or keys, so that a chunk's are on their way while the chunk before is worked on.
// One launch of each takes every prompt of a pass that is long enough (causal_conv.h `Prompts`): chunk c of the launch is a chunk of one of them, its rows counted from that prompt's first, and a
// block of the pass over the chunks walks one prompt's with its state. So does the convolution before the rule (conv_silu_prompts).
#define QG_C 64
#define QG_KS 65  // a bf16 row of 128 in shared memory: 64 words and one more
#define QG_LS 68  // a row of L, P or T': 64 floats and four more (16-byte rows: the substitution reads four at once)
__device__ __forceinline__ size_t qg_at(int c, int h, int nv) { return ((size_t)c * nv + h) * QG_C * QG_C; }
__device__ __forceinline__ size_t qg_kat(int c, int kh, int nk) { return ((size_t)c * nk + kh) * QG_C * 128; }

// Steps FROM to TO of the substitution T = (I + L)^-1 on a column x, L by columns (L[u][t] is row t's entry u): x[u] is done once the rows before it have taken their parts from it, and its own part is
// then taken from every row after it. A row's parts are taken in the order u = 0, 1, .. as they are a row at a time, so the bits are the same, and 63 - u rows at once wait for none of each other's sums.
template <int FROM, int TO>
__device__ __forceinline__ void qg_steps(const float* L, float* x) {
#pragma unroll
    for (int u = FROM; u < TO; u++) {
        const float xu = x[u];
#pragma unroll
        for (int t = (u + 1) & ~3; t < QG_C; t += 4) {
            const float4 l = *reinterpret_cast<const float4*>(L + u * QG_LS + t);
            if (t > u) x[t] = fmaf(-l.x, xu, x[t]);
            if (t + 1 > u) x[t + 1] = fmaf(-l.y, xu, x[t + 1]);
            if (t + 2 > u) x[t + 2] = fmaf(-l.z, xu, x[t + 2]);
            x[t + 3] = fmaf(-l.w, xu, x[t + 3]);
        }
    }
}

// Shared memory `sgp`: 2 * 64 * 128 bf16 + (3 * 64 * QG_LS + 192) floats (85,760 bytes); with TRI one matrix less (68,352: three blocks on a Hopper processor), T' lying where the normed queries and keys
// were, which nothing reads once L and P are made. The chunk's raw q and k rows come by cp.async into L and P's space, all at once; K K^T and Q K^T on the tensor cores (bf16 products, fp32 sums).
// TRI: L and T' lie by columns, so that a substitution's step and a column of T' are read four values at a time, and what is zero in L, P, T' and M whatever the inputs is neither made nor multiplied.
// A sum has the same parts in the same order either way but for products with those zeros, which leave it as it is: the same bits.
template <bool TRI>
__device__ __forceinline__ void gdn_prep_of(float* sgp, const bf16* xc, int C, const bf16* ba, int sba, const float* A_log, const bf16* dt_bias, const Prompts& ps, int nk, int nv, bf16* Thg, bf16* Tlg, bf16* Mg,
                                              float* Gg, bf16* Kng, bf16* Qng) {
    bf16* Kh = reinterpret_cast<bf16*>(sgp);  // the normed keys and queries [64][128] (swz)
    bf16* Qh = Kh + QG_C * 128;
    float* L = reinterpret_cast<float*>(Qh + QG_C * 128);
    float* P = L + QG_C * QG_LS;
    float* Tp = TRI ? sgp : P + QG_C * QG_LS;  // T'
    float* Gc = (TRI ? P : Tp) + QG_C * QG_LS;
    float* Bt = Gc + QG_C;
    const bf16* Rq = reinterpret_cast<const bf16*>(L);  // the raw rows [64][128], q then k
    const bf16* Rk = Rq + QG_C * 128;
    const int c = blockIdx.x, h = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    // (the chunk's first row is the pass's row t0; its prompt's rows end there or tc rows on)
    const int who = ps.of(c), in = (c - ps.first[who]) * QG_C;
    const int g3 = nv / nk, kh = h / g3, kd = nk * 128, t0 = ps.row[who] + in, tc = min(QG_C, ps.rows[who] - in);
    for (int e = tid; e < QG_C * 16; e += 256) {
        const int t = e >> 4, ch = e & 15;
        const bool ok = t < tc;
        const bf16* x = xc + (size_t)(t0 + (ok ? t : 0)) * C + ch * 8;
        cp16(s_addr(L + t * 64 + ch * 4), x + kh * 128, ok);
        cp16(s_addr(L + (QG_C + t) * 64 + ch * 4), x + kd + kh * 128, ok);
    }
    cp_commit();
    const float Ah = -expf(A_log[h]), dtb = b2f(dt_bias[h]);
    if (tid < QG_C) {
        const int t = tid;
        float g = 0.f, beta = 0.f;
        if (t < tc) {
            g = Ah * softplus_f(b2f(ba[(size_t)(t0 + t) * sba + nv + h]) + dtb);
            beta = 1.f / (1.f + expf(-b2f(ba[(size_t)(t0 + t) * sba + h])));
        }
        Gc[t] = g;
        Bt[t] = beta;
    }
    cp_wait<0>();
    __syncthreads();
    // the chunk's queries and keys normed and rounded to bf16 (kept for the scan by the key head's first value head)
    const bool first = h % g3 == 0;
    for (int t = warp; t < QG_C; t += 8) {
        float qv[4], kv[4], sq = 0.f, sk = 0.f;
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const int d = lane + 32 * e;
            qv[e] = b2f(Rq[t * 128 + d]);
            kv[e] = b2f(Rk[t * 128 + d]);
            sq += qv[e] * qv[e];
            sk += kv[e] * kv[e];
        }
        const float rq = rsqrtf(warp_sum(sq) + 1e-6f), rk = rsqrtf(warp_sum(sk) + 1e-6f);
#pragma unroll
        for (int e = 0; e < 4; e++) {
            const bf16 kb = f2b(kv[e] * rk), qb = f2b(qv[e] * rq);
            const int d = lane + 32 * e;
            Qh[swz(t, d >> 3) + (d & 7)] = qb;
            Kh[swz(t, d >> 3) + (d & 7)] = kb;
            if (first) {
                Kng[qg_kat(c, kh, nk) + t * 128 + lane + 32 * e] = kb;
                Qng[qg_kat(c, kh, nk) + t * 128 + lane + 32 * e] = qb;
            }
        }
    }
    if (tid == 0) {
        float a = 0.f;
#pragma unroll
        for (int t = 0; t < QG_C; t++) {
            a += Gc[t];
            Gc[t] = a;
        }
    }
    __syncthreads();
    // L (warps 0-3: K K^T) and P (warps 4-7: Q K^T), a warp 16 rows by the 64 columns; the tiles right of the diagonal are zeros
    {
        const int mi = lane >> 3, r8 = lane & 7, g4 = lane >> 2, c4 = lane & 3, r0 = (warp & 3) * 16;
        const bool isL = warp < 4;
        const bf16* A = isL ? Kh : Qh;
        float acc[8][4];
#pragma unroll
        for (int j = 0; j < 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            uint32_t a[4];
            ldsm4(a, s_addr(A + swz(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1))));
#pragma unroll
            for (int np = 0; np < 4; np++) {
                if (np * 16 > r0 + 15) break;
                uint32_t b[4];
                ldsm4(b, s_addr(Kh + swz(np * 16 + (mi >> 1) * 8 + r8, ks * 2 + (mi & 1))));
                mma16816(acc[2 * np], a, b[0], b[1]);
                mma16816(acc[2 * np + 1], a, b[2], b[3]);
            }
        }
        float* D = isL ? L : P;
        const bool turned = TRI && isL;
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int t = r0 + g4 + 8 * hf;
            const float gt = Gc[t], bt = isL ? Bt[t] : 1.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                if (TRI && 8 * j > r0 + 15) break;  // (right of the warp's diagonal tile)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int u = 8 * j + 2 * c4 + e;
                    const bool in = isL ? u < t : u <= t;
                    D[turned ? u * QG_LS + t : t * QG_LS + u] = in ? bt * expf(gt - Gc[u]) * acc[j][2 * hf + e] : 0.f;
                }
            }
        }
    }
    __syncthreads();
    const int ty = tid >> 4, tx = tid & 15;
    // T = (I + L)^-1 by forward substitution, a thread a column j (threads 0-63): T[t][j] = [t == j] - sum over u < t of L[t][u] T[u][j]; T' = T diag(beta) into shared memory and, as two bf16 parts, the scratch
    if (TRI && tid < QG_C) {
        const int j = tid;
        const size_t at = qg_at(c, h, nv) + j;
        float x[QG_C];
#pragma unroll
        for (int t = 0; t < QG_C; t++) x[t] = t == j ? 1.f : 0.f;
        // (above its row j a column is zeros: the second warp's take no part of the first 32 steps)
        if (warp == 0) qg_steps<0, 32>(L, x);
        qg_steps<32, 64>(L, x);
        const float bj = Bt[j];
#pragma unroll
        for (int t = 0; t < QG_C; t += 4) {
            const float4 tp = make_float4(x[t] * bj, x[t + 1] * bj, x[t + 2] * bj, x[t + 3] * bj);
            *reinterpret_cast<float4*>(Tp + j * QG_LS + t) = tp;
            const float v[4] = {tp.x, tp.y, tp.z, tp.w};
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const bf16 hi = f2b(v[e]);
                Thg[at + (t + e) * QG_C] = hi;
                Tlg[at + (t + e) * QG_C] = f2b(v[e] - b2f(hi));
            }
        }
    }
    if (!TRI && tid < QG_C) {
        const int j = tid;
        const size_t at = qg_at(c, h, nv) + j;
        float x[QG_C];
#pragma unroll
        for (int t = 0; t < QG_C; t++) {
            float a = t == j ? 1.f : 0.f;
#pragma unroll
            for (int u = 0; u < t; u += 4) {
                const float4 l = *reinterpret_cast<const float4*>(L + t * QG_LS + u);
                a = fmaf(-l.x, x[u], a);
                if (u + 1 < t) a = fmaf(-l.y, x[u + 1], a);
                if (u + 2 < t) a = fmaf(-l.z, x[u + 2], a);
                if (u + 3 < t) a = fmaf(-l.w, x[u + 3], a);
            }
            x[t] = a;
            const float tp = a * Bt[j];
            Tp[t * QG_LS + j] = tp;
            const bf16 hi = f2b(tp);
            Thg[at + t * QG_C] = hi;
            Tlg[at + t * QG_C] = f2b(tp - b2f(hi));
        }
    }
    __syncthreads();
    // M = P T' (lower triangular as both), bf16
    {
        float m[4][4] = {};
        if (TRI) {
            // (of the sums' 64 products a block b of 16 at a time: P has none for the rows above the block, T' none for the columns after it)
#pragma unroll
            for (int b = 0; b < 4; b++)
#pragma unroll
                for (int s2 = 16 * b; s2 < 16 * b + 16; s2 += 4) {
                    float4 pa[4], tb[4];
#pragma unroll
                    for (int r = b; r < 4; r++) pa[r] = *reinterpret_cast<const float4*>(P + (ty + 16 * r) * QG_LS + s2);
#pragma unroll
                    for (int cc = 0; cc <= b; cc++) tb[cc] = *reinterpret_cast<const float4*>(Tp + (tx + 16 * cc) * QG_LS + s2);
#pragma unroll
                    for (int r = b; r < 4; r++)
#pragma unroll
                        for (int cc = 0; cc <= b; cc++) {
                            m[r][cc] = fmaf(pa[r].x, tb[cc].x, m[r][cc]);
                            m[r][cc] = fmaf(pa[r].y, tb[cc].y, m[r][cc]);
                            m[r][cc] = fmaf(pa[r].z, tb[cc].z, m[r][cc]);
                            m[r][cc] = fmaf(pa[r].w, tb[cc].w, m[r][cc]);
                        }
                }
        }
        for (int s2 = TRI ? QG_C : 0; s2 < QG_C; s2++) {
            float pa[4], tb[4];
#pragma unroll
            for (int r = 0; r < 4; r++) {
                pa[r] = P[(ty + 16 * r) * QG_LS + s2];
                tb[r] = Tp[s2 * QG_LS + tx + 16 * r];
            }
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int cc = 0; cc < 4; cc++) m[r][cc] = fmaf(pa[r], tb[cc], m[r][cc]);
        }
        const size_t at = qg_at(c, h, nv);
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int cc = 0; cc < 4; cc++) Mg[at + (ty + 16 * r) * QG_C + tx + 16 * cc] = f2b(m[r][cc]);
    }
    if (tid < QG_C) Gg[((size_t)c * nv + h) * QG_C + tid] = Gc[tid];
}
extern "C" __global__ void __launch_bounds__(256, 1) gdn_prep(const bf16* xc, int C, const bf16* ba, int sba, const float* A_log, const bf16* dt_bias, const __grid_constant__ Prompts ps, int nk, int nv, bf16* Thg, bf16* Tlg, bf16* Mg,
                                                                float* Gg, bf16* Kng, bf16* Qng) {
    waits_first();
    extern __shared__ __align__(128) float sgp[];
    gdn_prep_of<false>(sgp, xc, C, ba, sba, A_log, dt_bias, ps, nk, nv, Thg, Tlg, Mg, Gg, Kng, Qng);
}
// (registers for three blocks a processor, as many as its shared memory lets a Hopper processor hold)
extern "C" __global__ void __launch_bounds__(256, 3) gdn_prep_tri(const bf16* xc, int C, const bf16* ba, int sba, const float* A_log, const bf16* dt_bias, const __grid_constant__ Prompts ps, int nk, int nv, bf16* Thg, bf16* Tlg, bf16* Mg,
                                                                    float* Gg, bf16* Kng, bf16* Qng) {
    waits_first();
    extern __shared__ __align__(128) float sgpt[];
    gdn_prep_of<true>(sgpt, xc, C, ba, sba, A_log, dt_bias, ps, nk, nv, Thg, Tlg, Mg, Gg, Kng, Qng);
}

// The pass over the chunks of a prompt's n rows on the tensor cores: a block a value head's 32 value columns and a prompt (grid nv x 4 x prompts), 8 warps, warp w a chunk's rows 16 (w % 4) by columns 16 (w / 4) in (a) and (b). A chunk:
// (a) K S0 and diag(exp G) Q S0, then the residual R = V - diag(exp G) K S0; (b) U = T' R, U' = diag(exp(G_last - G)) U and the outputs diag(exp G) Q S0 + M R (times 128^-0.5, bf16 into core [n, nv 128]);
// (c) S0 = exp(G_last) S0 + K^T U' (a warp 16 of the state's 128 rows by the 32 columns). The state stays in the warps' accumulators, fp32, from the first chunk to the last; its bf16 pair
// in shared memory is the products' B. A chunk's queries and keys share two buffers in turn (the next chunk's keys load into the queries' once (a) is done, its queries into the keys' once (c) is); T' and M load
// during (c), V into registers. Shared memory (`sgs2`) GDN_SCAN_SMEM (90,368 bytes).
// With a third buffer (BUFS 3: 107,008 bytes, two blocks on a Hopper processor) the next chunk's queries and decays load from the chunk's first moment on, so that the walk waits for none of a chunk's loads
// that was asked for only once the chunk before had ended; T' and M are waited for where they are first read, at (b). The arithmetic is the same.
// the element offset of 16-byte chunk c of a 64-byte row r (four chunks) or a 128-byte row (eight): the chunks XORed so that ldmatrix's eight rows meet no bank twice
__device__ __forceinline__ int sw32(int r, int c) { return r * 32 + ((c ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int sw64(int r, int c) { return r * 64 + ((c ^ (r & 7)) << 3); }
__device__ __forceinline__ void split_bf16(float a, float b, uint32_t& hi, uint32_t& lo) {
    hi = pack_bf16(a, b);
    const float2 h = bf2(hi);
    lo = pack_bf16(a - h.x, b - h.y);
}
template <int BUFS>
__device__ __forceinline__ void gdn_scan_of(bf16* sgs2, const bf16* Thg, const bf16* Tlg, const bf16* Mg, const float* Gg, const bf16* Kng, const bf16* Qng, const bf16* xc, int C, bf16* core,
                                              const Prompts& ps, int nk, int nv) {
    const bool ahead = BUFS == 3;
    bf16* X = sgs2;                    // buffers of [64][128] (swz): a chunk's queries in one, its keys in another (qb, kb)
    bf16* Th = X + BUFS * QG_C * 128;  // T''s parts [64][64] each (sw64)
    bf16* Tl = Th + QG_C * QG_C;
    bf16* Mb = Tl + QG_C * QG_C;     // M [64][64] (sw64)
    bf16* Sh = Mb + QG_C * QG_C;     // S0's parts [128][32] each (sw32)
    bf16* Sl = Sh + 128 * 32;
    bf16* Rh = Sl + 128 * 32;        // R's parts [64][32] each (sw32)
    bf16* Rl = Rh + QG_C * 32;
    bf16* Uh = Rl + QG_C * 32;       // U''s parts [64][32] each (sw32)
    bf16* Ul = Uh + QG_C * 32;
    float* Gs = reinterpret_cast<float*>(Ul + QG_C * 32);  // the decays [64], with three buffers of two chunks in turn
    // (three buffers: a chunk's keys lie where the queries before them did, and its queries where nothing was)
    auto qb = [&](int c) { return X + (ahead ? 2 * c % 3 : c & 1) * QG_C * 128; };
    auto kb = [&](int c) { return X + (ahead ? (2 * c + 1) % 3 : (c + 1) & 1) * QG_C * 128; };
    auto gb = [&](int c) { return Gs + (ahead ? (c & 1) * QG_C : 0); };
    const int h = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int kh = h / (nv / nk), kd = nk * 128, vd = nv * 128, mi = lane >> 3, r8 = lane & 7, g4 = lane >> 2, c4 = lane & 3;
    const float scale = rsqrtf(128.f);
    // (the prompt's rows, its outputs and its first chunk's place in the scratch: from here on it is a pass of its own)
    const int who = blockIdx.z, n = ps.rows[who], c0 = ps.first[who], chunks = ps.first[who + 1] - c0;
    xc += (size_t)ps.row[who] * C;
    core += (size_t)ps.row[who] * vd;
    float* state = reinterpret_cast<float*>(ps.state[who]);
    const int r0 = (warp & 3) * 16, i0 = 16 * warp, nh = warp >> 2;
    auto load_q = [&](int c) {
        const bf16* src = Qng + qg_kat(c0 + c, kh, nk);
        bf16* dst = qb(c);
        float* g = gb(c);
        for (int e = tid; e < QG_C * 16; e += 256) cp16(s_addr(dst + swz(e >> 4, e & 15)), src + (e >> 4) * 128 + (e & 15) * 8, true);
        if (tid < 16) cp16(s_addr(g + 4 * tid), Gg + ((size_t)(c0 + c) * nv + h) * QG_C + 4 * tid, true);
    };
    auto load_k = [&](int c) {
        const bf16* src = Kng + qg_kat(c0 + c, kh, nk);
        bf16* dst = kb(c);
        for (int e = tid; e < QG_C * 16; e += 256) cp16(s_addr(dst + swz(e >> 4, e & 15)), src + (e >> 4) * 128 + (e & 15) * 8, true);
    };
    auto load_t = [&](int c) {
        const size_t at = qg_at(c0 + c, h, nv);
        for (int e = tid; e < QG_C * 8; e += 256) {
            const int r = e >> 3, ch = e & 7;
            cp16(s_addr(Th + sw64(r, ch)), Thg + at + r * QG_C + ch * 8, true);
            cp16(s_addr(Tl + sw64(r, ch)), Tlg + at + r * QG_C + ch * 8, true);
            cp16(s_addr(Mb + sw64(r, ch)), Mg + at + r * QG_C + ch * 8, true);
        }
    };
    // a warp's region of V: rows r0 + g4 (+ 8), columns 16 nh + 8 j + 2 c4 (+ 1) of the block's 32
    uint32_t vr[2][2];
    auto load_v = [&](int c) {
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int t = c * QG_C + r0 + g4 + 8 * hf;
            const bf16* src = xc + (size_t)min(t, n - 1) * C + 2 * kd + h * 128 + cb * 32 + 16 * nh + 2 * c4;
#pragma unroll
            for (int j = 0; j < 2; j++) vr[hf][j] = t < n ? *reinterpret_cast<const uint32_t*>(src + 8 * j) : 0u;
        }
    };
    load_q(0);
    load_k(0);
    load_t(0);
    cp_commit();
    load_v(0);
    // the state: warp w's rows 16 w + g4 (+ 8), columns 8 j + 2 c4 (+ 1) of the block's 32
    float* st = state + (size_t)h * 128 * 128 + cb * 32;
    float sa[4][4];
    auto put_s = [&]() {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                uint32_t hi, lo;
                split_bf16(sa[j][2 * hf], sa[j][2 * hf + 1], hi, lo);
                const int o = sw32(i0 + g4 + 8 * hf, j) + 2 * c4;
                *reinterpret_cast<uint32_t*>(Sh + o) = hi;
                *reinterpret_cast<uint32_t*>(Sl + o) = lo;
            }
    };
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const float2 v = *reinterpret_cast<const float2*>(st + (size_t)(i0 + g4 + 8 * hf) * 128 + 8 * j + 2 * c4);
            sa[j][2 * hf] = v.x;
            sa[j][2 * hf + 1] = v.y;
        }
    put_s();
    if (ahead) {
        cp_wait<0>();
        __syncthreads();
    }
    for (int c = 0; c < chunks; c++) {
        const int t0 = c * QG_C, tc = min(QG_C, n - t0);
        const bool more = c + 1 < chunks;
        if (!ahead) {
            cp_wait<0>();
            __syncthreads();  // (the chunk's loads and the state's pair are in)
        } else if (more) {
            // (the chunk's queries, keys and decays and the state's pair are in since the barrier before; the third buffer is free)
            load_q(c + 1);
            cp_commit();
        }
        const bf16* Qb = qb(c);
        const bf16* Kb = kb(c);
        const float* G = gb(c);
        // (a) a warp's region of K S0 (S0's high and low parts) and of Q S0 (its high part)
        float ks_[2][4], qs[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) ks_[j][e] = qs[j][e] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 8; ks++) {
            uint32_t ak[4], aq[4], bh[4], bl[4];
            ldsm4(ak, s_addr(Kb + swz(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1))));
            ldsm4(aq, s_addr(Qb + swz(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1))));
            const int o = sw32(ks * 16 + (mi & 1) * 8 + r8, nh * 2 + (mi >> 1));
            ldsm4t(bh, s_addr(Sh + o));
            ldsm4t(bl, s_addr(Sl + o));
            mma16816(ks_[0], ak, bl[0], bl[1]);
            mma16816(ks_[1], ak, bl[2], bl[3]);
            mma16816(ks_[0], ak, bh[0], bh[1]);
            mma16816(ks_[1], ak, bh[2], bh[3]);
            mma16816(qs[0], aq, bh[0], bh[1]);
            mma16816(qs[1], aq, bh[2], bh[3]);
        }
        const float gl = G[QG_C - 1];
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const float e = expf(G[r0 + g4 + 8 * hf]);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const float2 v = bf2(vr[hf][j]);
                uint32_t hi, lo;
                split_bf16(v.x - e * ks_[j][2 * hf], v.y - e * ks_[j][2 * hf + 1], hi, lo);
                const int o = sw32(r0 + g4 + 8 * hf, nh * 2 + j) + 2 * c4;
                *reinterpret_cast<uint32_t*>(Rh + o) = hi;
                *reinterpret_cast<uint32_t*>(Rl + o) = lo;
                qs[j][2 * hf] *= e;
                qs[j][2 * hf + 1] *= e;
            }
        }
        if (ahead) {
            // (T' and M: all that was asked for but the next queries, where there are any)
            if (more)
                cp_wait<1>();
            else
                cp_wait<0>();
        }
        __syncthreads();  // (R is in; every warp is done with the queries)
        if (more) {
            load_k(c + 1);
            cp_commit();
            load_v(c + 1);
        }
        // (b) the region's U = T' R (both parts of each), U' into shared memory, and outputs diag(exp G) Q S0 + M R
        float u[2][4];
#pragma unroll
        for (int j = 0; j < 2; j++) u[j][0] = u[j][1] = u[j][2] = u[j][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            uint32_t ah[4], al[4], am[4], bh[4], bl[4];
            ldsm4(ah, s_addr(Th + sw64(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1))));
            ldsm4(al, s_addr(Tl + sw64(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1))));
            ldsm4(am, s_addr(Mb + sw64(r0 + (mi & 1) * 8 + r8, ks * 2 + (mi >> 1))));
            const int o = sw32(ks * 16 + (mi & 1) * 8 + r8, nh * 2 + (mi >> 1));
            ldsm4t(bh, s_addr(Rh + o));
            ldsm4t(bl, s_addr(Rl + o));
            mma16816(u[0], al, bh[0], bh[1]);
            mma16816(u[1], al, bh[2], bh[3]);
            mma16816(u[0], ah, bl[0], bl[1]);
            mma16816(u[1], ah, bl[2], bl[3]);
            mma16816(u[0], ah, bh[0], bh[1]);
            mma16816(u[1], ah, bh[2], bh[3]);
            mma16816(qs[0], am, bh[0], bh[1]);
            mma16816(qs[1], am, bh[2], bh[3]);
        }
#pragma unroll
        for (int hf = 0; hf < 2; hf++) {
            const int t = r0 + g4 + 8 * hf;
            const float d = expf(gl - G[t]);
            if (t < tc) {
                bf16* op = core + (size_t)(t0 + t) * vd + h * 128 + cb * 32 + 16 * nh + 2 * c4;
#pragma unroll
                for (int j = 0; j < 2; j++) *reinterpret_cast<uint32_t*>(op + 8 * j) = pack_bf16(qs[j][2 * hf] * scale, qs[j][2 * hf + 1] * scale);
            }
#pragma unroll
            for (int j = 0; j < 2; j++) {
                uint32_t hi, lo;
                split_bf16(u[j][2 * hf] * d, u[j][2 * hf + 1] * d, hi, lo);
                const int o = sw32(t, nh * 2 + j) + 2 * c4;
                *reinterpret_cast<uint32_t*>(Uh + o) = hi;
                *reinterpret_cast<uint32_t*>(Ul + o) = lo;
            }
        }
        __syncthreads();  // (U' is in; every warp is done with T', M and R)
        if (more) {
            load_t(c + 1);
            cp_commit();
        }
        // (c) the state's update
        const float el = expf(gl);
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) sa[j][e] *= el;
#pragma unroll
        for (int ks = 0; ks < 4; ks++) {
            uint32_t a[4];
            ldsm4t(a, s_addr(Kb + swz(ks * 16 + (mi >> 1) * 8 + r8, (i0 >> 3) + (mi & 1))));
#pragma unroll
            for (int np = 0; np < 2; np++) {
                uint32_t bh[4], bl[4];
                const int o = sw32(ks * 16 + (mi & 1) * 8 + r8, np * 2 + (mi >> 1));
                ldsm4t(bh, s_addr(Uh + o));
                ldsm4t(bl, s_addr(Ul + o));
                mma16816(sa[2 * np], a, bl[0], bl[1]);
                mma16816(sa[2 * np], a, bh[0], bh[1]);
                mma16816(sa[2 * np + 1], a, bl[2], bl[3]);
                mma16816(sa[2 * np + 1], a, bh[2], bh[3]);
            }
        }
        put_s();
        if (more) {
            if (ahead) cp_wait<1>();  // (the next queries, decays and keys: all but T' and M)
            __syncthreads();          // (every warp is done with this chunk's keys and G)
            if (!ahead) {
                load_q(c + 1);
                cp_commit();
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
        for (int hf = 0; hf < 2; hf++) *reinterpret_cast<float2*>(st + (size_t)(i0 + g4 + 8 * hf) * 128 + 8 * j + 2 * c4) = make_float2(sa[j][2 * hf], sa[j][2 * hf + 1]);
}
extern "C" __global__ void __launch_bounds__(256, 1) gdn_scan(const bf16* Thg, const bf16* Tlg, const bf16* Mg, const float* Gg, const bf16* Kng, const bf16* Qng, const bf16* xc, int C,
                                                                bf16* core, const __grid_constant__ Prompts ps, int nk, int nv) {
    waits_first();
    extern __shared__ __align__(128) bf16 sgs2[];
    gdn_scan_of<2>(sgs2, Thg, Tlg, Mg, Gg, Kng, Qng, xc, C, core, ps, nk, nv);
}
extern "C" __global__ void __launch_bounds__(256, 1) gdn_scan_ahead(const bf16* Thg, const bf16* Tlg, const bf16* Mg, const float* Gg, const bf16* Kng, const bf16* Qng, const bf16* xc, int C,
                                                                      bf16* core, const __grid_constant__ Prompts ps, int nk, int nv) {
    waits_first();
    extern __shared__ __align__(128) bf16 sgsa[];
    gdn_scan_of<3>(sgsa, Thg, Tlg, Mg, Gg, Kng, Qng, xc, C, core, ps, nk, nv);
}

// The causal convolution and SiLU before the rule (conv_silu's) for every prompt of a pass in one launch: grid C / 256 by the runs of all of them, a run of one prompt's rows, which reads that prompt's
// state before its first row and leaves it the last three.
extern "C" __global__ void conv_silu_prompts(const bf16* x, int xs, const bf16* w, bf16* y, int C, int cut, const __grid_constant__ Prompts ps) {
    waits_first();
    const int who = ps.of(blockIdx.y);
    bf16* st = reinterpret_cast<bf16*>(ps.state[who]);
    conv_silu_of(x + (size_t)ps.row[who] * xs, xs, w, st, KeepLast<bf16>{st}, y + (size_t)ps.row[who] * C, blockIdx.y - ps.first[who], cut, ps.rows[who], C);
}
