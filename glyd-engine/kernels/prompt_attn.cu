// The attention of a prompt's rows in tiles of keys that are on their way before they are multiplied, one form for heads of 64, 128, 256 and 512 (after attn.cu: its arguments,
// scores and sinks).
//
// The order is FlashAttention-2's, as attn_pf_t's: S = Q K^T a tile of keys at a time, the online softmax, O += P V. As there, and as in the kernel vLLM runs on these GPUs
// (vllm/v1/attention/ops/triton_unified_attention.py, read and timed beside this one, none of its code here), a block's rows are packed: every query head of one key head, so that they
// share the tile. What is new is where a block waits. Its tiles are copied ahead (cp.async: one tile is multiplied while the next is on its way), and a tile costs few instructions besides
// its products: the place of a block of 16 keys is found once, by the tile before; the rows' bounds are looked at in the tiles that hold one; the sums are scaled in the tiles that raise a
// maximum. In a short chunk each processor has a block or two and so only a warp or two a scheduler, which wait on their own instructions: those were most of the time.
//
// A row group is 16 packed rows and PT_HV warps. The products Q K^T are cut over the group's warps by keys, each warp all channels, and P V by channels, each warp all keys: a warp keeps
// its channels' sums and nothing is added between warps. The rows' largest scores and P go from warp to warp through shared memory. Tiles begin at multiples of their size in the
// sequence, so a row's sums are the same bits wherever its prompt was cut and whatever rows are beside it: a key that is not the row's adds a zero, and a maximum that another row raises
// scales this one's sums by 1.

// HV: a group's warps. RG: a block's groups. KT: a tile's keys. QS: the queries in shared memory, for the forms whose warps have no registers left for them.
constexpr int PT_ST = 2;  // the tiles in shared memory: the one that is multiplied and the next
// Shared memory (src/kern/prompt_attn.rs `Form::smem`): the tiles' keys and values, then the queries and P where they are there. 16 bytes past each row, so that the 8 rows ldmatrix reads
// meet no bank twice; the maxima lie in those of the first tile.
__host__ __device__ constexpr int pt_smem(int d, int hv, int rg, int kt, bool qs) { return (PT_ST * 2 * kt * (d + 8) + (qs ? rg * 16 * (d + 8) : 0) + (hv > 1 ? rg * 16 * (kt + 8) : 0)) * 2; }

// The rows of one sequence that a block takes some of, and the keys it reads of them: n rows from row t0 of the launch on, the block's first packed row r0 of theirs, the sequence's block table, the
// positions from .. to (every key of the rows: 0 and none past the last), and, of a step whose keys are cut into parts (`PARTS`: step_attn.cu), the place of this part's sums in `AttnArgs::part`.
struct TileRows {
    int n, t0, r0;
    const int* tab;
    int from, to, place;
};

template <int D, int HV, int RG, int KT, bool QS, bool PARTS = false>
__device__ __forceinline__ void attn_tile_t(const AttnArgs& a, const TileRows& at_rows) {
    constexpr int ST = PT_ST;
    constexpr int KS = D + 8, C8 = D / 8, KW = KT / HV, NK = KW / 8, NW = RG * HV, NT = 32 * NW, DV = D / HV, PS = KT + 8, BM = 16 * RG, NB = KT / 16;
    constexpr int KC = NT / C8, STEP = KC >= 16 ? 16 : KC >= 8 ? 8 : KC >= 4 ? 4 : KC >= 2 ? 2 : 1, NF = STEP * C8;  // the keys that the threads copy at once, and the threads that do
    static_assert(NF <= NT, "a copy's threads take whole keys");
    static_assert(pt_smem(D, HV, RG, KT, QS) <= 232448, "a block's shared memory");
    // a warp keeps a row's sum in parts of 16 keys of a tile where a head's width has forms of one warp a group and of two (256): added in the same order, they are the same bits
    constexpr int NS = D == 256 ? KW / 16 : 1;
    extern __shared__ __align__(16) unsigned char at_pt_sm[];
    bf16* const tiles = reinterpret_cast<bf16*>(at_pt_sm);
    [[maybe_unused]] bf16* const Qs = tiles + ST * 2 * KT * KS;  // [BM][KS]
    [[maybe_unused]] bf16* const Ps = Qs + (QS ? BM * KS : 0);   // [BM][PS]
    const int n = at_rows.n, t0 = at_rows.t0, r0 = at_rows.r0, nq = a.nq, nk = a.nk, G = nq / nk, W = a.window, nr = n * G, cap = a.cap;
    const int* const tab = at_rows.tab;
    const int* const kpos = a.kpos + t0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, m8 = lane >> 3;
    const int rg = warp / HV, hf = warp % HV;
    // warp h of the group's largest score (at the end its sum) of the group's row r: 4 of them in the 16 bytes past a row of the first tile
    static_assert(NW * 4 <= ST * 2 * KT, "a warp's 16 numbers in the padding of 4 rows");
    [[maybe_unused]] const auto Ms = [&](int h, int r) -> float& { return reinterpret_cast<float*>(tiles + (((rg * HV + h) * 4 + (r >> 2)) * KS + D))[r & 3]; };
    const int kvh = blockIdx.y;
    // the block's keys lo (its first row's first) .. hi (past its last row's), and in0 .. in1, those that every row of it takes: a row's last key is at or after the row before's
    const int pf = kpos[min(r0 / G, n - 1)], pl = kpos[min((r0 + BM - 1) / G, n - 1)];
    const int lo = max(at_rows.from, W > 0 ? pf - W + 1 : 0), hi = min(at_rows.to, pl + 1), in0 = W > 0 ? max(0, pl - W + 1) : 0, in1 = pf + 1;
    // the warp's rows ra (g) and rb (g + 8): their tokens, query heads, positions and windows' first keys
    const int ra = r0 + rg * 16 + g, rb = ra + 8;
    const bool ia = ra < nr, ib = rb < nr;
    const int wa = ia ? ra / G : 0, wb = ib ? rb / G : 0, ta = t0 + wa, tb = t0 + wb, ha = kvh * G + ra % G, hb = kvh * G + rb % G;
    const int pa = ia ? kpos[wa] : -1, pb = ib ? kpos[wb] : -1;
    const int la = W > 0 ? pa - W + 1 : 0, lb = W > 0 ? pb - W + 1 : 0;
    // a score is its dot product times sl, in log2 units, or at_score's where it is capped. (Scores that an attention rounds to bf16 are not for this kernel: a dot product that lies near the middle
    // of two values goes to one or the other by its last bits, which the order of the channels' sum decides, and the row is then a sixteenth of a score off)
    const bool capped = a.softcap > 0.f;
    const float sl = capped ? 1.f : a.sl2;

    // tile i holds the keys from (j0 + i) KT on. at: where the next tile's blocks of 16 keys begin in the cache, found a tile before the copy that uses them (its table's entry, or the next
    // place of the ring)
    const int j0 = lo / KT, nt = (hi + KT - 1) / KT - j0;
    int at[NB], ring = tab ? 0 : (j0 * KT) % cap;
    const auto look = [&](int i) {
#pragma unroll
        for (int b = 0; b < NB; b++) {
            if (tab) {
                const int kb = (j0 + i) * NB + b;
                at[b] = i < nt && kb * 16 < hi ? __ldg(tab + kb) * 16 : 0;
            } else {
                at[b] = ring;
                ring += 16;
                if (ring >= cap) ring -= cap;
            }
        }
    };
    const size_t stride = (size_t)nk * D;
    const int row0 = threadIdx.x / C8, c8 = threadIdx.x % C8;
    const uint32_t doff = s_addr(tiles) + (row0 * KS + c8 * 8) * 2;
    // a tile's copy: thread x the 16 bytes c8 of keys row0, row0 + STEP, ... and of their values
    const auto fill = [&](int i) {
        const int k0 = (j0 + i) * KT;
        const uint32_t d0 = doff + (i % ST) * (2 * KT * KS * 2);
        if (threadIdx.x >= NF) return;
        // (a ring whose places are no multiple of 16 ends inside a block)
        bool whole = k0 >= lo && k0 + KT <= hi;
#pragma unroll
        for (int b = 0; b < NB; b++) whole = whole && (tab || at[b] + 16 <= cap);
        if (whole) {
            const size_t off = (size_t)kvh * D + row0 * stride + c8 * 8;
#pragma unroll
            for (int r = 0; r < KT; r += STEP) {
                const size_t from = (size_t)(unsigned)(at[r / 16] + r % 16) * stride + off;
                cp16(d0 + r * KS * 2, a.kc + from, true);
                cp16(d0 + (KT + r) * KS * 2, a.vc + from, true);
            }
        } else {
            // (zeros for the keys that no row of the block takes: what lies in their places may be no number)
#pragma unroll
            for (int r = 0; r < KT; r += STEP) {
                const int kp = k0 + r + row0;
                int place = at[r / 16] + r % 16 + row0;
                if (!tab && place >= cap) place -= cap;
                const bool ok = kp >= lo && kp < hi;
                const size_t from = ok ? ((size_t)(unsigned)place * nk + kvh) * D + c8 * 8 : 0;
                cp16(d0 + r * KS * 2, a.kc + from, ok);
                cp16(d0 + (KT + r) * KS * 2, a.vc + from, ok);
            }
        }
    };
    look(0);
#pragma unroll
    for (int i = 0; i < ST - 1; i++) {
        if (i < nt) fill(i);
        cp_commit();
        look(i + 1);
    }
    // the queries' A fragments, 16 channels a step (zeros past the chunk's rows): in registers, or the block's rows in shared memory
    uint32_t qa[QS ? 1 : D / 16][4];
    if constexpr (!QS) {
        const uint32_t* qx = reinterpret_cast<const uint32_t*>(a.qo + ((size_t)ta * nq + ha) * D);
        const uint32_t* qy = reinterpret_cast<const uint32_t*>(a.qo + ((size_t)tb * nq + hb) * D);
#pragma unroll
        for (int ks = 0; ks < D / 16; ks++) {
            qa[ks][0] = ia ? qx[8 * ks + t4] : 0u;
            qa[ks][1] = ib ? qy[8 * ks + t4] : 0u;
            qa[ks][2] = ia ? qx[8 * ks + 4 + t4] : 0u;
            qa[ks][3] = ib ? qy[8 * ks + 4 + t4] : 0u;
        }
    } else {
        for (int c = threadIdx.x; c < BM * C8; c += NT) {
            const int r = c / C8, q8 = c % C8, x = r0 + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (x < nr) v = *reinterpret_cast<const uint4*>(a.qo + ((size_t)(t0 + x / G) * nq + kvh * G + x % G) * D + q8 * 8);
            *reinterpret_cast<uint4*>(Qs + r * KS + q8 * 8) = v;
        }
    }
    float acc[DV / 8][4];  // O: rows ra (acc[j][0], [1]) and rb ([2], [3]), channels hf DV + 8 j + 2 t4 and the next
#pragma unroll
    for (int j = 0; j < DV / 8; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
    float ma = -INFINITY, mb = -INFINITY, sa[NS], sb[NS];
#pragma unroll
    for (int i = 0; i < NS; i++) sa[i] = sb[i] = 0.f;
    // where the lane's 16 bytes of the queries, the keys and the values begin (ldmatrix)
    [[maybe_unused]] const uint32_t qb = s_addr(Qs) + ((rg * 16 + (m8 & 1) * 8 + (lane & 7)) * KS + (m8 >> 1) * 8) * 2;
    [[maybe_unused]] const uint32_t kb = s_addr(tiles) + ((hf * KW + (m8 >> 1) * 8 + (lane & 7)) * KS + (m8 & 1) * 8) * 2;
    [[maybe_unused]] const uint32_t kb1 = s_addr(tiles) + ((hf * KW + (lane & 7)) * KS + m8 * 8) * 2;
    const uint32_t vb = s_addr(tiles) + ((KT + (m8 & 1) * 8 + (lane & 7)) * KS + hf * DV + (m8 >> 1) * 8) * 2;
    for (int i = 0; i < nt; i++) {
        const int k0 = (j0 + i) * KT;
        cp_wait<ST - 2>();
        __syncthreads();  // (tile i is in, and every warp is done with tile i - 1, whose room the next one takes)
        if (i + ST - 1 < nt) fill(i + ST - 1);
        cp_commit();
        look(i + ST);
        const uint32_t so = (i % ST) * (2 * KT * KS * 2);
        float s[NK][4];
        [[maybe_unused]] uint32_t b8[4];
#pragma unroll
        for (int j = 0; j < NK; j++) s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.f;
#pragma unroll
        for (int ks = 0; ks < D / 16; ks++) {
            if constexpr (QS) ldsm4(qa[0], qb + ks * 32);
#pragma unroll
            for (int np = 0; np < NK / 2; np++) {
                uint32_t b[4];
                ldsm4(b, kb + so + (np * 16 * KS + ks * 16) * 2);
                mma16816(s[2 * np], qa[QS ? 0 : ks], b[0], b[1]);
                mma16816(s[2 * np + 1], qa[QS ? 0 : ks], b[2], b[3]);
            }
            if constexpr (NK == 1) {  // (8 keys a warp: a load is their channels of two steps)
                if ((ks & 1) == 0) ldsm4(b8, kb1 + so + ks * 32);
                mma16816(s[0], qa[QS ? 0 : ks], b8[2 * (ks & 1)], b8[2 * (ks & 1) + 1]);
            }
        }
        if (capped) {
#pragma unroll
            for (int j = 0; j < 4 * NK; j++) s[j >> 2][j & 3] = at_score(a, s[j >> 2][j & 3]);
        }
        if (k0 < in0 || k0 + KT > in1) {
#pragma unroll
            for (int j = 0; j < 2 * NK; j++) {
                const int kp = k0 + hf * KW + (j >> 1) * 8 + 2 * t4 + (j & 1);
                if (kp < la || kp > pa) s[j >> 1][j & 1] = -INFINITY;
                if (kp < lb || kp > pb) s[j >> 1][2 + (j & 1)] = -INFINITY;
            }
        }
        float mxa = s[0][0], mxb = s[0][2];
#pragma unroll
        for (int j = 1; j < 2 * NK; j++) {
            mxa = fmaxf(mxa, s[j >> 1][j & 1]);
            mxb = fmaxf(mxb, s[j >> 1][2 + (j & 1)]);
        }
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 1));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 1));
        mxa = fmaxf(mxa, __shfl_xor_sync(0xffffffffu, mxa, 2));
        mxb = fmaxf(mxb, __shfl_xor_sync(0xffffffffu, mxb, 2));
        if constexpr (HV > 1) {
            if (t4 == 0) {
                Ms(hf, g) = mxa;
                Ms(hf, g + 8) = mxb;
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < HV; h++) {
                mxa = fmaxf(mxa, Ms(h, g));
                mxb = fmaxf(mxb, Ms(h, g + 8));
            }
        }
        mxa = fmaxf(ma, mxa * sl);
        mxb = fmaxf(mb, mxb * sl);
        // (a row that has met no key of its own yet: its scores are all -infinity, and so is its maximum)
        const float na = mxa == -INFINITY ? 0.f : -mxa, nb = mxb == -INFINITY ? 0.f : -mxb;
        float xa[NS], xb[NS];
#pragma unroll
        for (int i = 0; i < NS; i++) {
            float u = 0.f, v = 0.f;
#pragma unroll
            for (int j = i * (NK / NS); j < (i + 1) * (NK / NS); j++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    s[j][e] = ex2(fmaf(s[j][e], sl, na));
                    s[j][2 + e] = ex2(fmaf(s[j][2 + e], sl, nb));
                    u += s[j][e];
                    v += s[j][2 + e];
                }
            }
            u += __shfl_xor_sync(0xffffffffu, u, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            xa[i] = u + __shfl_xor_sync(0xffffffffu, u, 2);
            xb[i] = v + __shfl_xor_sync(0xffffffffu, v, 2);
        }
        if (__any_sync(0xffffffffu, mxa != ma || mxb != mb)) {
            const float ca = ex2(ma + na), cb = ex2(mb + nb);
            ma = mxa;
            mb = mxb;
#pragma unroll
            for (int i = 0; i < NS; i++) {
                sa[i] *= ca;
                sb[i] *= cb;
            }
#pragma unroll
            for (int j = 0; j < DV / 8; j++) {
                acc[j][0] *= ca;
                acc[j][1] *= ca;
                acc[j][2] *= cb;
                acc[j][3] *= cb;
            }
        }
#pragma unroll
        for (int i = 0; i < NS; i++) {
            sa[i] += xa[i];
            sb[i] += xb[i];
        }
        if constexpr (HV > 1) {
            bf16* const pp = Ps + rg * 16 * PS + hf * KW;
#pragma unroll
            for (int j = 0; j < NK; j++) {
                *reinterpret_cast<uint32_t*>(pp + g * PS + j * 8 + 2 * t4) = pack_bf16(s[j][0], s[j][1]);
                *reinterpret_cast<uint32_t*>(pp + (g + 8) * PS + j * 8 + 2 * t4) = pack_bf16(s[j][2], s[j][3]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int kk = 0; kk < KT / 16; kk++) {
            uint32_t p4[4];
            if constexpr (HV > 1) {
                ldsm4(p4, s_addr(Ps + (rg * 16 + (m8 & 1) * 8 + (lane & 7)) * PS + kk * 16 + (m8 >> 1) * 8));
            } else {
                p4[0] = pack_bf16(s[2 * kk][0], s[2 * kk][1]);
                p4[1] = pack_bf16(s[2 * kk][2], s[2 * kk][3]);
                p4[2] = pack_bf16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
                p4[3] = pack_bf16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
            }
#pragma unroll
            for (int np = 0; np < DV / 16; np++) {
                uint32_t b[4];
                ldsm4t(b, vb + so + (kk * 16 * KS + np * 16) * 2);
                mma16816(acc[2 * np], p4, b[0], b[1]);
                mma16816(acc[2 * np + 1], p4, b[2], b[3]);
            }
        }
    }
    // the rows' sums, the parts and warps in the order of their keys
    float ya = sa[0], yb = sb[0];
#pragma unroll
    for (int i = 1; i < NS; i++) {
        ya += sa[i];
        yb += sb[i];
    }
    if constexpr (HV > 1) {
        __syncthreads();
        if (t4 == 0) {
            Ms(hf, g) = ya;
            Ms(hf, g + 8) = yb;
        }
        __syncthreads();
        ya = Ms(0, g);
        yb = Ms(0, g + 8);
#pragma unroll
        for (int h = 1; h < HV; h++) {
            ya += Ms(h, g);
            yb += Ms(h, g + 8);
        }
    }
    if constexpr (PARTS) {
        // (this part's sums as they are, each row's with its largest score and the probabilities' sum behind it: attn_step_merge divides, and adds a sink)
        const size_t row = D + 2;
        float *const qx = a.part + (((size_t)ta * nq + ha) * a.S + at_rows.place) * row, *const qy = a.part + (((size_t)tb * nq + hb) * a.S + at_rows.place) * row;
#pragma unroll
        for (int j = 0; j < DV / 8; j++) {
            if (ia) *reinterpret_cast<float2*>(qx + hf * DV + 2 * t4 + j * 8) = make_float2(acc[j][0], acc[j][1]);
            if (ib) *reinterpret_cast<float2*>(qy + hf * DV + 2 * t4 + j * 8) = make_float2(acc[j][2], acc[j][3]);
        }
        if (hf == 0 && t4 == 0) {
            if (ia) *reinterpret_cast<float2*>(qx + D) = make_float2(ma, ya);
            if (ib) *reinterpret_cast<float2*>(qy + D) = make_float2(mb, yb);
        }
        return;
    }
    // (a sink's share of each row's sum, as attn_rows_t adds it)
    if (a.sink) {
        if (ia) ya += at_sink(a, ta, ha, ma);
        if (ib) yb += at_sink(a, tb, hb, mb);
    }
    const float va = 1.f / ya, vc = 1.f / yb;
    bf16* const oa = a.out + (size_t)ta * a.os + ha * D + hf * DV + 2 * t4;
    bf16* const ob = a.out + (size_t)tb * a.os + hb * D + hf * DV + 2 * t4;
#pragma unroll
    for (int j = 0; j < DV / 8; j++) {
        if (ia) *reinterpret_cast<__nv_bfloat162*>(oa + j * 8) = __floats2bfloat162_rn(acc[j][0] * va, acc[j][1] * va);
        if (ib) *reinterpret_cast<__nv_bfloat162*>(ob + j * 8) = __floats2bfloat162_rn(acc[j][2] * vc, acc[j][3] * vc);
    }
}

// (each launched as its form in src/kern/prompt_attn.rs says)
#define ATTN_TILE(NAME, D, HV, RG, KT, QS) \
    extern "C" __global__ void __launch_bounds__(32 * HV * RG) attn_tile_##NAME(const __grid_constant__ AttnArgs a) { \
        attn_tile_t<D, HV, RG, KT, QS>(a, {a.n, 0, (int)(gridDim.x - 1 - blockIdx.x) * 16 * RG, a.tab, 0, 0x7fffffff, 0}); /* (the blocks with the most keys first) */ \
    }
ATTN_TILE(64, 64, 1, 4, 64, false)
ATTN_TILE(128, 128, 1, 4, 32, false)
ATTN_TILE(256, 256, 1, 4, 32, true)
ATTN_TILE(256_few, 256, 2, 2, 32, false)
ATTN_TILE(512, 512, 2, 2, 16, true)
ATTN_TILE(512_wide, 512, 4, 2, 32, false)
