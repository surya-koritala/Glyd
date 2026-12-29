// The attention over latents on the tensor cores: 32 query heads of a row in one block (16 for latents of 1,024), which reads each latent once for all of them (after mla.cu and dsv4.cu: the places of their
// tokens). In place of mla_attn, a block a head, for the latents most releases have.
//
// A cached token is one latent that every head reads, its key and its value, so the attention is one of many query heads over one key head, and the plan is that of FlashInfer's kernel for it, which vLLM
// and SGLang run (vllm/v1/attention/backends/mla/flashinfer_mla.py, sglang/srt/layers/attention/flashinfer_mla_backend.py and FlashInfer, https://github.com/flashinfer-ai/flashinfer; all Apache License
// 2.0; the copyright of their contributors): a block's rows are query heads, a tile of latents is copied once for both products, and a row's tokens are cut into parts that a second kernel weighs. None of
// their code is here: the loop is `attn_tile_t`'s, itself after FlashAttention-2. Changed: the queries and the probabilities are two bf16 numbers each, the nearest one and the nearest to what that left, so
// that the sums are those of mla_attn's fp32 queries and probabilities, where theirs round both to one bf16; and the parts are mla_attn's, cut by the row's own number of tokens.

// KR: the latent's channels, the value's; KS: the scores', the latent's and the shared key part's. HV: the warps that share 16 heads, each a part of the values' channels: 4, or 8 for latents of 1,024, so that a
// warp has registers for its part's sums; a block of 8 warps has 32 heads or 16.
constexpr int MT_KT = 32, MT_NW = 8, MT_PS = MT_KT + 8;
__host__ __device__ constexpr int mt_heads(int hv) { return MT_NW / hv * 16; }
// A block's shared memory (src/kern/mla_tiles.rs `smem`): two tiles of latents, the queries' two parts, the probabilities' two, the warps' largest scores, the places of three tiles' tokens, and where two warps
// have half of a score's channels each, their sums.
__host__ __device__ constexpr int mt_smem(int ks, int hv) {
    return (2 * (MT_KT + mt_heads(hv)) * (ks + 8) + 2 * mt_heads(hv) * MT_PS) * 2 + MT_NW * 16 * 4 + 3 * MT_KT * 8 + (hv > 4 ? MT_NW * 32 * 16 : 0);
}

// The attention of a block's heads from h0 on (of NH) over the row's tokens first .. end: `query(r, j)` channels j and j + 1 of head h0 + r's query, `at(t)` where token t's latent is, and `out(h, m, z, c, one)` where head h's
// sums go, KR values: from its largest score m in log2 units and its probabilities' sum z (m -infinity: no tokens), with what the sums are multiplied by in c, and `one` for a single thread a head. 256 threads.
template <int KR, int KS, int HV, class Query, class At, class Out>
__device__ __forceinline__ void mla_tiles_t(int h0, int NH, int first, int end, float scale, const Query& query, const At& at, const Out& out) {
    constexpr int KT = MT_KT, BM = mt_heads(HV), CS = HV / 4, PS = MT_PS, RS = KS + 8, C8 = KS / 8, DV = KR / HV, NT = 32 * MT_NW;
    static_assert(KS % (32 * CS) == 0 && DV % 16 == 0 && (CS == 1 || CS == 2), "a warp's steps of channels");
    static_assert(mt_smem(KS, HV) <= 232448, "a block's shared memory");
    extern __shared__ __align__(16) unsigned char mt_sm[];
    bf16* const tiles = reinterpret_cast<bf16*>(mt_sm);  // [2][KT][RS]
    bf16* const Qs = tiles + 2 * KT * RS;                // [2][BM][RS]
    bf16* const Ps = Qs + 2 * BM * RS;                   // [2][BM][PS]
    const bf16** const Lt = reinterpret_cast<const bf16**>(Ps + 2 * BM * PS);  // [3][KT]
    float* const Mx = reinterpret_cast<float*>(Lt + 3 * KT);                   // [MT_NW][16]
    [[maybe_unused]] float4* const Hs = reinterpret_cast<float4*>(Mx + MT_NW * 16);  // [MT_NW][32], where CS is 2
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, m8 = lane >> 3;
    // (hk: the eight of a tile's tokens whose scores a warp has a hand in; hc: which part of their channels)
    const int rg = warp / HV, hf = warp % HV, hk = hf % 4, hc = hf / 4, nt = (end - first + KT - 1) / KT;
    // where tile k's latents lie (null: past the last token), found a tile before the copy that uses them
    const auto look = [&](int k) {
        const int t = first + k * KT + tid;
        if (tid < KT) Lt[(k % 3) * KT + tid] = t < end ? at(t) : nullptr;
    };
    const auto fill = [&](int k) {
        const uint32_t to = s_addr(tiles) + (k & 1) * (KT * RS * 2);
#pragma unroll
        for (int c = tid; c < KT * C8; c += NT) {
            const int r = c / C8, c8 = c % C8;
            const bf16* const from = Lt[(k % 3) * KT + r];
            cp16(to + (r * RS + c8 * 8) * 2, from + c8 * 8, from != nullptr);
        }
    };
    look(0);
    // the queries of the block's heads, each number as the bf16 nearest to it and the bf16 nearest to what that left (zeros past the last head)
    for (int c = tid; c < BM * (KS / 2); c += NT) {
        const int r = c / (KS / 2), j = 2 * (c % (KS / 2));
        const float2 v = h0 + r < NH ? query(r, j) : make_float2(0.f, 0.f);
        const uint32_t hi = pack_bf16(v.x, v.y);
        const float2 u = bf2(hi);
        *reinterpret_cast<uint32_t*>(Qs + r * RS + j) = hi;
        *reinterpret_cast<uint32_t*>(Qs + (BM + r) * RS + j) = pack_bf16(v.x - u.x, v.y - u.y);
    }
    __syncthreads();
    if (nt > 0) fill(0);
    cp_commit();
    look(1);
    float acc[DV / 8][4];  // O: heads g (acc[j][0], [1]) and g + 8 ([2], [3]) of the group, channels hf DV + 8 j + 2 t4 and the next
#pragma unroll
    for (int j = 0; j < DV / 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    float ma = -INFINITY, mb = -INFINITY, za = 0.f, zb = 0.f;
    const float sl = scale * 1.4426950408889634f;  // (scores in log2 units)
    const uint32_t qb = s_addr(Qs) + ((rg * 16 + (m8 & 1) * 8 + (lane & 7)) * RS + (m8 >> 1) * 8) * 2, qlo = BM * RS * 2;
    const uint32_t kb = s_addr(tiles) + ((hk * 8 + (lane & 7)) * RS + m8 * 8) * 2;
    const int c0 = hc * (KS / CS) * 2;  // (bytes to the warp's part of a row's channels)
    const uint32_t vb = s_addr(tiles) + (((m8 & 1) * 8 + (lane & 7)) * RS + hf * DV + (m8 >> 1) * 8) * 2;
    const uint32_t pb = s_addr(Ps) + ((rg * 16 + (m8 & 1) * 8 + (lane & 7)) * PS + (m8 >> 1) * 8) * 2, plo = BM * PS * 2;
    for (int k = 0; k < nt; k++) {
        cp_wait<0>();
        __syncthreads();  // (tile k is in, and every warp is done with tile k - 1, whose room the next one takes)
        if (k + 1 < nt) fill(k + 1);
        cp_commit();
        look(k + 2);
        const uint32_t so = (k & 1) * (KT * RS * 2);
        float s[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t b8[4];
#pragma unroll
        for (int ks = 0; ks < KS / CS / 16; ks++) {
            uint32_t q[4];
            if ((ks & 1) == 0) ldsm4(b8, kb + so + c0 + ks * 32);  // (8 tokens' channels of two steps)
            ldsm4(q, qb + c0 + ks * 32);
            mma16816(s, q, b8[2 * (ks & 1)], b8[2 * (ks & 1) + 1]);
            ldsm4(q, qb + qlo + c0 + ks * 32);
            mma16816(s, q, b8[2 * (ks & 1)], b8[2 * (ks & 1) + 1]);
        }
        if constexpr (CS == 2) {  // (both parts of the scores together, the first channels' first, in both warps)
            Hs[warp * 32 + lane] = make_float4(s[0], s[1], s[2], s[3]);
            __syncthreads();
            const int w0 = rg * HV + hk;
            const float4 a = Hs[w0 * 32 + lane], b = Hs[(w0 + 4) * 32 + lane];
            s[0] = a.x + b.x, s[1] = a.y + b.y, s[2] = a.z + b.z, s[3] = a.w + b.w;
        }
        const int t = first + k * KT + hk * 8 + 2 * t4;
#pragma unroll
        for (int e = 0; e < 2; e++)
            if (t + e >= end) s[e] = s[2 + e] = -INFINITY;
        float mxa = fmaxf(s[0], s[1]), mxb = fmaxf(s[2], s[3]);
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
        if (t4 == 0) {
            Mx[warp * 16 + g] = mxa;
            Mx[warp * 16 + g + 8] = mxb;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < HV; h++) {
            mxa = fmaxf(mxa, Mx[(rg * HV + h) * 16 + g]);
            mxb = fmaxf(mxb, Mx[(rg * HV + h) * 16 + g + 8]);
        }
        mxa = fmaxf(ma, mxa * sl);
        mxb = fmaxf(mb, mxb * sl);
        float ua = 0.f, ub = 0.f;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            s[e] = ex2(fmaf(s[e], sl, -mxa));
            s[2 + e] = ex2(fmaf(s[2 + e], sl, -mxb));
            ua += s[e];
            ub += s[2 + e];
        }
        ua += __shfl_xor_sync(0xffffffffu, ua, 1);
        ub += __shfl_xor_sync(0xffffffffu, ub, 1);
        ua += __shfl_xor_sync(0xffffffffu, ua, 2);
        ub += __shfl_xor_sync(0xffffffffu, ub, 2);
        const float ca = ex2(ma - mxa), cb = ex2(mb - mxb);
        ma = mxa;
        mb = mxb;
        za = fmaf(za, ca, ua);
        zb = fmaf(zb, cb, ub);
#pragma unroll
        for (int j = 0; j < DV / 8; j++) {
            acc[j][0] *= ca;
            acc[j][1] *= ca;
            acc[j][2] *= cb;
            acc[j][3] *= cb;
        }
        if (hc == 0) {
            bf16* const pp = Ps + rg * 16 * PS + hk * 8 + 2 * t4;
            const uint32_t pa = pack_bf16(s[0], s[1]), pc = pack_bf16(s[2], s[3]);
            const float2 ha = bf2(pa), hb = bf2(pc);
            *reinterpret_cast<uint32_t*>(pp + g * PS) = pa;
            *reinterpret_cast<uint32_t*>(pp + (g + 8) * PS) = pc;
            *reinterpret_cast<uint32_t*>(pp + (BM + g) * PS) = pack_bf16(s[0] - ha.x, s[1] - ha.y);
            *reinterpret_cast<uint32_t*>(pp + (BM + g + 8) * PS) = pack_bf16(s[2] - hb.x, s[3] - hb.y);
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KT / 16; kk++) {
            uint32_t hi[4], lo[4];
            ldsm4(hi, pb + kk * 32);
            ldsm4(lo, pb + plo + kk * 32);
#pragma unroll
            for (int np = 0; np < DV / 16; np++) {
                uint32_t b[4];
                ldsm4t(b, vb + so + (kk * 16 * RS + np * 16) * 2);
                mma16816(acc[2 * np], hi, b[0], b[1]);
                mma16816(acc[2 * np], lo, b[0], b[1]);
                mma16816(acc[2 * np + 1], hi, b[2], b[3]);
                mma16816(acc[2 * np + 1], lo, b[2], b[3]);
            }
        }
    }
    // the heads' sums of the probabilities, the warps' in the order of their tokens
    __syncthreads();
    if (t4 == 0) {
        Mx[warp * 16 + g] = za;
        Mx[warp * 16 + g + 8] = zb;
    }
    __syncthreads();
    za = zb = 0.f;
#pragma unroll
    for (int h = 0; h < 4; h++) {  // (the warps of the four parts of the tokens)
        za += Mx[(rg * HV + h) * 16 + g];
        zb += Mx[(rg * HV + h) * 16 + g + 8];
    }
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const int h = h0 + rg * 16 + g + 8 * e;
        if (h >= NH) continue;
        float m = e ? mb : ma, z = e ? zb : za, c = 1.f;
        float* const o = out(h, m, z, c, hf == 0 && t4 == 0);
#pragma unroll
        for (int j = 0; j < DV / 8; j++) *reinterpret_cast<float2*>(o + hf * DV + 8 * j + 2 * t4) = make_float2(acc[j][2 * e] * c, acc[j][2 * e + 1] * c);
    }
}

// mla_attn's arguments and outputs. Grid (ceil(NH / a block's heads), rows, splits), 256 threads.
template <int KR, int KS, int HV>
__device__ __forceinline__ void mla_tiles_rows(const float* qa, const bf16* lat, int ls, const int* tab, long long ts, const int* sel, const int* cnt, float* olat, float* part, int Tmax, int NH, float scale,
                                               int splits, const float* sinks, int window) {
    const int i = blockIdx.y, sp = blockIdx.z, h0 = blockIdx.x * mt_heads(HV);
    tab = ml_row_tab(tab, ts, i);
    // (a window: the positions before it are no tokens of the row)
    const int skip = (!sel && window > 0) ? max(0, cnt[i] - window) : 0;
    const int T = cnt[i] - skip, per = (T + splits - 1) / splits, first = min(T, sp * per);
    const float* const q = qa + ((size_t)i * NH + h0) * KS;
    const int* const picks = sel ? sel + (size_t)i * Tmax : nullptr;
    mla_tiles_t<KR, KS, HV>(
        h0, NH, first, min(T, first + per), scale, [&](int r, int j) { return *reinterpret_cast<const float2*>(q + (size_t)r * KS + j); },
        [&](int t) { return lat + ml_place(tab, picks ? picks[t] : skip + t) * ls; },
        [&](int h, float m, float z, float& c, bool one) {
            if (splits > 1) {
                float* const o = part + (((size_t)i * NH + h) * splits + sp) * (KR + 2);
                if (one) *reinterpret_cast<float2*>(o + KR) = make_float2(m * 0.6931471805599453f, z);
                return o;
            }
            // (a sink's logit beside the scores, as mla_attn takes it: the sums carried to the larger of it and the largest score. No tokens at all: zeros)
            if (sinks) {
                const float sk = sinks[h] * 1.4426950408889634f, ms = fmaxf(m, sk);
                c = m == -INFINITY ? 0.f : exp2f(m - ms);
                z = z * c + exp2f(sk - ms);
            }
            c = z > 0.f ? c / z : 0.f;
            return olat + ((size_t)i * NH + h) * KR;
        });
}

#define MLA_TILES(KR, KS, HV) \
    extern "C" __global__ void __launch_bounds__(256, 1) mla_tiles_##KS(const float* qa, const bf16* lat, int ls, const int* tab, long long ts, const int* sel, const int* cnt, float* olat, float* part, int Tmax, int NH, \
                                                                        float scale, int splits, const float* sinks, int window) { \
        waits_first(); \
        mla_tiles_rows<KR, KS, HV>(qa, lat, ls, tab, ts, sel, cnt, olat, part, Tmax, NH, scale, splits, sinks, window); \
    }
MLA_TILES(512, 512, 4)
MLA_TILES(512, 576, 4)
MLA_TILES(1024, 1088, 8)

// DeepSeek-V4's attention over its window's keys and its compressed entries (dsv4.cu), a latent of 512 channels a head reads whole: v4_attn_scores' arguments and tokens, a row's tokens cut into `splits` parts, whose
// sums go to part [(t H + h) splits + z][514]. Grid (ceil(H / 32), rows, splits), 256 threads.
extern "C" __global__ void __launch_bounds__(256, 1) v4_tiles(const bf16* q, const bf16* ring, int cap, const int* ktab, long long kts, const bf16* cache, const int* ctab, long long cts, const int* sel, const int* cnt, int k,
                                                              const int* pos, float* part, int H, int splits, int window, int ratio, float scale, const int* last) {
    waits_first();
    const int t = blockIdx.y, sp = blockIdx.z, h0 = blockIdx.x * mt_heads(4), p = pos[t];
    const int L = p < 0 ? 0 : v4_keys(p, window, ratio, cnt, t, last), per = (L + splits - 1) / splits, first = min(L, sp * per);
    ktab = v4_row_tab(ktab, kts, t);
    ctab = v4_row_tab(ctab, cts, t);
    const bf16* const qt = q + ((size_t)t * H + h0) * V4_HD;
    mla_tiles_t<V4_HD, V4_HD, 4>(
        h0, H, first, min(L, first + per), scale, [&](int r, int j) { return bf2(*reinterpret_cast<const uint32_t*>(qt + r * V4_HD + j)); },
        [&](int j) { return v4_key_row(j, p, window, last, ring, cap, ktab, cache, ctab, sel, k, t); },
        [&](int h, float m, float z, float&, bool one) {
            float* const o = part + (((size_t)t * H + h) * splits + sp) * (V4_HD + 2);
            if (one) *reinterpret_cast<float2*>(o + V4_HD) = make_float2(m, z);
            return o;
        });
}

// v4_tiles' parts of each (row, head) added in the order of their tokens with the sink's share, divided and rounded; then as v4_attn_out ends: the rotary taken off the last 64 channels at the row's position, into o in
// the grouped low rank's order. Block (row, head), 256 threads, two channels each. A row at a negative position is zeros.
extern "C" __global__ void __launch_bounds__(256) v4_tiles_merge(const float* part, const float* sink, const int* pos, const float* cs, const float* sn, bf16* o, int n, int H, int hpg, int splits, int t0) {
    waits_first();
    const int t = blockIdx.x, h = blockIdx.y, c = 2 * threadIdx.x, p = pos[t];
    const float* const pp = part + ((size_t)t * H + h) * splits * (V4_HD + 2);
    float mx = sink[h] * 1.4426950408889634f;
    const float sk = mx;
    for (int s = 0; s < splits; s++) mx = fmaxf(mx, pp[(size_t)s * (V4_HD + 2) + V4_HD]);
    float a = 0.f, b = 0.f, z = 0.f;
    for (int s = 0; s < splits; s++) {
        const float* const x = pp + (size_t)s * (V4_HD + 2);
        if (x[V4_HD] == -INFINITY) continue;  // (a part without tokens)
        const float w = exp2f(x[V4_HD] - mx);
        z = fmaf(x[V4_HD + 1], w, z);
        a = fmaf(x[c], w, a);
        b = fmaf(x[c + 1], w, b);
    }
    z += exp2f(sk - mx);
    a = b2f(f2b(a / z));
    b = b2f(f2b(b / z));
    if (c >= V4_HD - V4_RD && p >= 0) {
        const size_t at = (size_t)p * (V4_RD / 2) + (c - (V4_HD - V4_RD)) / 2;
        v4_rot(a, b, cs[at], -sn[at]);
    }
    *reinterpret_cast<uint32_t*>(o + (((size_t)(h / hpg) * n + t0 + t) * hpg + h % hpg) * V4_HD + c) = pack_bf16(a, b);
}
