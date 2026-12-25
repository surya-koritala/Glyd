// The product of a pass of many rows by a whole matrix on Hopper (sm_90a), by wgmma, on the four-, five- and six-bit block layouts (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T. Included by engine.cu after fold.cu, whose
// library it takes its barriers and copies from; src/dense_hopper.rs launches it.
//
// After the dense product of humming (humming-kernels 0.1.21, https://github.com/vllm-project/humming, Apache License 2.0: include/humming/kernel/humming_ws.cuh, and what its tuner picks for this GPU,
// humming/tune/sm90.py). Taken from it: one block a processor for the whole launch, with a thread that only feeds beside warpgroups that decode the codes of 16 columns from shared memory straight into the
// registers wgmma reads the weights from; the next columns' codes read while the present ones multiply (here decoded too); tiles of up to 176 rows of x by 256 outputs, as few of them as the rows need; blocks in clusters that read
// their rows of x from memory once for all; and the registers shared out between the feeding threads and the multiplying ones. Changed here: the weights in our packs' own steps, no second order of them stored; two
// forms of scale by one source; every tile's stages shared out in one run of equal parts, where humming cuts whole waves and a rest by rules of their own; and a tile that several blocks share added up from places
// of their own in the blocks' order, where humming adds as they come: the same sum in every run.
//
// A stage of the ring is 64 columns: the rows' values as wgmma wants them (128 bytes a row, rows of eight swizzled, by a tensor map) and the codes and scales as the pack holds them. The feeding thread waits until
// every warpgroup that reads a stage has let it go, orders its copies and leaves; they count themselves in on the stage's barrier. The sums are not the bits of the older products: wgmma adds a row's terms in an
// order of its own, and a tile's columns are cut where the blocks' shares end, which the number of rows moves. One launch gives the same bits every time.
//
// The registers are shared out with setmaxnreg: a block's threads begin with an equal share, the feeding warps give most of theirs back and the others take them. The shares must add up to no more than what the block
// began with, or the others wait for ever: `Form` counts them.

namespace dh {
// ROWS rows of x by WG * 128 outputs a block (WG warpgroups multiply, two row blocks of 64 outputs each), CL blocks a cluster side by side along the outputs, at most MOST stages in shared memory. EXACT: the layout whose
// scales have twelve bits of their own form (glib::Int4H); else a scale is a bf16 (glib::Int4, Int5 and Int6, by BITS).
template <bool EXACT_, int BITS_, int ROWS_, int CL_, int MOST_> struct Form {
    static constexpr bool EXACT = EXACT_;
    static constexpr bool FEW = ROWS_ <= 64;  // (a step's rows: blocks that share a tile hand over the sums of the rows there are, not of all the tile has)
    static constexpr int BITS = BITS_, HIGH = 128 * (BITS - 4);  // (a step's bytes of the bits above a code's low four, which come before those)
    static constexpr int ROWS = ROWS_, WG = 2, CL = CL_, BLOCKS = 2 * WG, STEP = 128 * BITS, BLOCK = 4 * STEP + 2 * 128;  // (a row block's bytes of a stage: four steps of codes, the scales of two pairs of steps)
    static constexpr int XB = ROWS * 128, SLOT = (XB + BLOCKS * BLOCK + 1023) / 1024 * 1024, TURN = ROWS * 64 * BLOCKS * 2, ROOM = 227 * 1024 - 1024 - 256 - TURN;
    static constexpr int NS = ROOM / SLOT < MOST_ ? ROOM / SLOT : MOST_, SHARED = 1024 + NS * SLOT + TURN + 256;  // (TURN: a tile's sums on their way out; 256: the barriers)
    static constexpr int THREADS = 128 * WG + 128, FEEDS = 40, EACH = 65536 / THREADS / 8 * 8, FREE = (EACH * THREADS - 128 * FEEDS) / (128 * WG) / 8 * 8, USES = FREE < 232 ? FREE : 232;
    static constexpr int PART = ROWS * 64 * BLOCKS;  // a block's sums of a tile, floats
    static_assert(128 * FEEDS + 128 * WG * USES <= EACH * THREADS, "the multiplying warps would wait for registers for ever");
    static_assert(!EXACT || BITS == 4);
    static_assert(NS >= 2, "a stage is filled while another is read");
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// d [64, ROWS] += (or = where `acc` is 0) the products of 64 outputs by ROWS rows over 16 columns: the weights in registers, the rows in shared memory at the descriptor `at`.
#define DH_RA "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
#define DH_DA "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
#define DH_RB "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63"
#define DH_DB "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
#define DH_RC "%64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79"
#define DH_DC "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79])
#define DH_RD "%80, %81, %82, %83, %84, %85, %86, %87"
#define DH_DD "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87])
#define DH_WGMMA(ROWS, REGS, OUTS, A0, A1, A2, A3, AT, ACC) \
    __device__ __forceinline__ void wgmma(float (&d)[ROWS / 2], const uint32_t (&a)[4], uint64_t at, int acc) { \
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " ACC ", 0;\nwgmma.mma_async.sync.aligned.m64n" #ROWS "k16.f32.bf16.bf16 {" REGS "}, {" A0 ", " A1 ", " A2 ", " A3 "}, " AT ", p, 1, 1, 0;\n}\n" \
                     : OUTS : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(at), "r"(acc)); \
    }
#define DH_COMMA ,
DH_WGMMA(64, DH_RA, DH_DA, "%32", "%33", "%34", "%35", "%36", "%37")
DH_WGMMA(128, DH_RA ", " DH_RB, DH_DA DH_COMMA DH_DB, "%64", "%65", "%66", "%67", "%68", "%69")
DH_WGMMA(160, DH_RA ", " DH_RB ", " DH_RC, DH_DA DH_COMMA DH_DB DH_COMMA DH_DC, "%80", "%81", "%82", "%83", "%84", "%85")
DH_WGMMA(176, DH_RA ", " DH_RB ", " DH_RC ", " DH_RD, DH_DA DH_COMMA DH_DB DH_COMMA DH_DC DH_COMMA DH_DD, "%88", "%89", "%90", "%91", "%92", "%93")

typedef __nv_bfloat162 bf2;
__device__ __forceinline__ bf2 as_bf2(uint32_t v) { return *reinterpret_cast<const bf2*>(&v); }
__device__ __forceinline__ uint32_t bits(bf2 v) { return *reinterpret_cast<const uint32_t*>(&v); }

// The two scales of a lane's word `sc`, of pairs 0 and 1 and of pairs 2 and 3 of 32 columns, as the weights of both halves of those columns are multiplied by them. A scale of twelve bits is the sum of two bf16s, its
// first eight bits (`hi`) and its last four (`rest`): both scales of the word at once, `top` their signs and exponents, `base` the pack's own exponent in both halves of a word.
struct Scales {
    uint32_t hi, rest;
    template <bool EXACT> __device__ __forceinline__ void set(uint32_t sc, uint32_t base) {
        hi = sc, rest = 0;
        if constexpr (EXACT) {
            const uint32_t top = (sc & 0x80008000u) | ((((sc >> 11) & 0x000F000Fu) + base) << 7), least = top - 0x02000200u;
            hi = top | ((sc >> 4) & 0x007F007Fu), rest = bits(__hsub2(as_bf2(least | (sc & 0x000F000Fu)), as_bf2(least)));
        }
    }
};
// The eight weights of 16 columns that a lane holds of a row block: `lo` the low four bits of their codes (pair r at bits 4 r and 16 + 4 r), `hi` the bits above those (BITS - 4 of each, pair r at bits (BITS - 4) r and as
// far above 16), `sc` their scales. Into `a` in wgmma's order (pairs 0, 2, 1, 3), each weight the bits Fmt::decode gives it.
template <class C> __device__ __forceinline__ void weights(uint32_t lo, uint32_t hi, const Scales& sc, uint32_t (&a)[4]) {
    constexpr int H = C::BITS - 4;
    constexpr uint32_t MIDDLE = 0x43004300u | (0x00010001u << (C::BITS - 1)), MASK = ((1u << H) - 1) * 0x00010001u;
    const bf2 middle = as_bf2(MIDDLE);  // (a code under bf16's exponent of 128, less 128 and the middle of the layout's codes)
    const bf2 h0 = as_bf2(__byte_perm(sc.hi, 0, 0x1010)), h1 = as_bf2(__byte_perm(sc.hi, 0, 0x3232));
    const auto code = [&](int r) {
        uint32_t v = ((lo >> (4 * r)) & 0x000F000Fu) | 0x43004300u;
        if (H > 0) v |= ((hi >> (H * r)) & MASK) << 4;
        return __hsub2(as_bf2(v), middle);
    };
    if constexpr (!C::EXACT) {
        a[0] = bits(__hmul2(code(0), h0)), a[2] = bits(__hmul2(code(1), h0)), a[1] = bits(__hmul2(code(2), h1)), a[3] = bits(__hmul2(code(3), h1));
    } else {
        // (a code by a scale's last four bits is exact, four bits by four: one rounding of the sum of both products is the rounded product of the code and the whole scale)
        const bf2 l0 = as_bf2(__byte_perm(sc.rest, 0, 0x1010)), l1 = as_bf2(__byte_perm(sc.rest, 0, 0x3232));
        const auto weight = [&](int r, bf2 h, bf2 l) {
            const bf2 k = code(r);
            return bits(__hfma2(k, h, __hmul2(k, l)));
        };
        a[0] = weight(0, h0, l0), a[2] = weight(1, h0, l0), a[1] = weight(2, h1, l1), a[3] = weight(3, h1, l1);
    }
}

// Sums of many inputs. The tensor cores round towards zero each time they add products to a sum in fp32, so that a sum of many inputs in a row leans towards zero, in step with their number (over a real prompt's inputs on an
// H100 by 3 parts in a million at 3,840 of them and 15 at 15,360, 2026-12-25). So the warps start their sums anew every so many columns: a sum is cut in two without a loss, itself rounded to bf16, which is set aside, and
// the rest, exact and at most a 256th of it, which stays in the register. When the two are joined again they are added to nearest.
// The part set aside is in bf16 because it lies in the shared memory the finished tile goes out by, which is empty until then and has two bytes a sum. A second set of registers would not fit: the sums take up to 176 of the
// 232 a thread can have.
template <class C> __device__ __forceinline__ void set_aside(float (&d)[2][C::ROWS / 2], int4* kept, bool some, bool more) {  // `some`: a part is there, to be joined first; `more`: columns follow, so set aside
    constexpr int E = C::ROWS / 16;  // (eight sums a piece)
#pragma unroll
    for (int q = 0; q < 2 * E; q++) {
        float* const v = &d[q / E][8 * (q % E)];
        if (some) {
            const int4 h = kept[128 * q];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t two = reinterpret_cast<const uint32_t*>(&h)[i >> 1];
                v[i] += __uint_as_float(i & 1 ? two & 0xFFFF0000u : two << 16);
            }
        }
        if (more) {
            int4 h;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const uint32_t two = bits(__floats2bfloat162_rn(v[2 * i], v[2 * i + 1]));
                reinterpret_cast<uint32_t*>(&h)[i] = two;
                // (a sum that is infinite stays so: what is no number gives way to the other of fminf's two)
                v[2 * i] = fminf(v[2 * i] - __uint_as_float(two << 16), 0x1p126f), v[2 * i + 1] = fminf(v[2 * i + 1] - __uint_as_float(two & 0xFFFF0000u), 0x1p126f);
            }
            kept[128 * q] = h;
        }
    }
}
#endif

// No more than `run` stages of a tile are added up in a row.
template <class C>
__device__ __forceinline__ void many(const CUtensorMap& xmap, const uint8_t* data, const uint8_t* scales, uint32_t base_exponent, __nv_bfloat16* Y, int O, int K, int M, float4* parts, int* done, int run) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int NT = C::ROWS, CL = C::CL, WG = C::WG, NS = C::NS, F = NT / 2;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __shared__ int came;
    const uint32_t raw = (uint32_t)__cvta_generic_to_shared(smem_raw), base = (raw + 1023) & ~1023u, full = base + NS * C::SLOT + C::TURN, empty = full + 8 * NS;
    uint8_t* const sm = smem_raw + (base - raw);
    const uint32_t twice = base_exponent * 0x00010001u;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int rank = 0;
    if constexpr (CL > 1) asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int RB = O / 64, G = (RB + C::BLOCKS * CL - 1) / (C::BLOCKS * CL), S = K / 64, T = (M + NT - 1) / NT;
    const int64_t nb = gridDim.x / CL, me = blockIdx.x / CL, all = (int64_t)G * T * S;
    const auto cut = [&](int64_t b) { return b * all / nb; };
    const int64_t u0 = cut(me);
    const int n = (int)(cut(me + 1) - u0), p0 = (int)(u0 / S), s0 = (int)(u0 - (int64_t)p0 * S);
    if (tid == 0) {
        for (int i = 0; i < NS; i++) glib::mbar_init(full + 8 * i, 1), glib::mbar_init(empty + 8 * i, WG * CL);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    else __syncthreads();
    if (warp >= 4 * WG) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(C::FEEDS));
        if (tid != 128 * WG) return;
        int g = p0 % G, t = p0 / G, s = s0;
        for (int j = 0; j < n; j++) {
            const int sl = j % NS;
            const uint32_t to = base + sl * C::SLOT, bar = full + 8 * sl;
            if (j >= NS) glib::mbar_wait(empty + 8 * sl, (j / NS - 1) & 1);
            glib::mbar_expect_tx(bar, C::XB + C::BLOCKS * C::BLOCK);
            if constexpr (CL > 1) glib::tma_2d_mc(to + rank * (C::XB / CL), &xmap, s * 64, t * NT + rank * (NT / CL), bar, (uint16_t)((1 << CL) - 1));
            else glib::tma_2d(to, &xmap, s * 64, t * NT, bar);
#pragma unroll
            for (int r = 0; r < C::BLOCKS; r++) {
                const int64_t rb = min((g * CL + rank) * C::BLOCKS + r, RB - 1);  // (past the matrix: its last row block, whose sums are not written)
                const uint32_t w = to + C::XB + r * C::BLOCK;
                glib::bulk_g2s(w, data + (rb * S * 4 + 4 * s) * C::STEP, 4 * C::STEP, bar);
                glib::bulk_g2s(w + 4 * C::STEP, scales + (rb * S * 2 + 2 * s) * 128, 256, bar);
            }
            if (++s == S) {
                s = 0;
                if (++g == G) g = 0, t++;
            }
        }
        for (int j = max(0, n - NS); j < n; j++) glib::mbar_wait(empty + 8 * (j % NS), (j / NS) & 1);  // (the cluster's other blocks copy into this one's memory, and arrive there)
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(C::USES));
    const int wg = tid >> 7, w = warp & 3, ct = tid & 127;
    float d[2][F];
#pragma unroll
    for (int i = 0; i < 2 * F; i++) d[i / F][i % F] = 0.f;
    uint32_t A[2][2][4], lo[2], hi[2] = {0, 0};
    Scales sc[2];
    const auto keep_d = [&]() {
#pragma unroll
        for (int i = 0; i < 2 * F; i++) asm volatile("" : "+f"(d[i / F][i % F])::"memory");
    };
    const auto keep_a = [&](uint32_t (&a)[2][4]) {
#pragma unroll
        for (int i = 0; i < 8; i++) asm volatile("" : "+r"(a[i >> 2][i & 3])::"memory");
    };
    // the codes of 16 columns (kk of a stage's four) of this warp's outputs of both row blocks, and before the first and the third the scales, which two pieces share
    const auto read = [&](int j, int kk) {
#pragma unroll
        for (int b = 0; b < 2; b++) {
            const uint8_t* const p = sm + j % NS * C::SLOT + C::XB + (2 * wg + b) * C::BLOCK;
            const uint8_t* const step = p + kk * C::STEP;
            lo[b] = *reinterpret_cast<const uint32_t*>(step + C::HIGH + (w >> 1) * 256 + lane * 8 + (w & 1) * 4);
            if (C::BITS == 5) hi[b] = reinterpret_cast<const uint32_t*>(step)[lane] >> (4 * w);
            if (C::BITS == 6) hi[b] = reinterpret_cast<const uint32_t*>(step)[lane + 32 * (w >> 1)] >> (8 * (w & 1));
            if (!(kk & 1)) sc[b].template set<C::EXACT>(*reinterpret_cast<const uint32_t*>(p + 4 * C::STEP + (kk >> 1) * 128 + (lane >> 2) * 16 + w * 4), twice);
        }
    };
    const auto decode = [&](uint32_t (&a)[2][4]) {
#pragma unroll
        for (int b = 0; b < 2; b++) weights<C>(lo[b], hi[b], sc[b], a[b]);
    };
    const auto let_go = [&](int j) {  // (warp 0's first lanes, one on each block of the cluster: the products of all four warps are done, so their reads are)
        const uint32_t go = w == 0 && lane < CL, bar = empty + 8 * (j % NS);
        if constexpr (CL > 1) asm volatile("{\n.reg .pred p;\n.reg .b32 ra;\nsetp.ne.u32 p, %1, 0;\nmapa.shared::cluster.u32 ra, %0, %2;\n@p mbarrier.arrive.shared::cluster.b64 _, [ra];\n}\n" ::"r"(bar), "r"(go), "r"(lane) : "memory");
        else asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(go) : "memory");
    };
    __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(sm + NS * C::SLOT + wg * (C::TURN / WG));
    int4* const aside = reinterpret_cast<int4*>(out) + ct;
    for (int j = 0, p = p0, s = s0; j < n; p++, s = 0) {
        const int len = min(S - s, n - j), end = j + len, begin = j;
        bool kept = false;  // (whether a part of the tile's sums is set aside)
        glib::mbar_wait(full + 8 * (j % NS), (j / NS) & 1);
        read(j, 0);
        decode(A[0]);
        for (; j < end; j++) {
            const uint64_t desc = glib::sw128_desc(base + j % NS * C::SLOT);
#pragma unroll
            for (int kk = 0; kk < 4; kk++) {
                keep_d(), keep_a(A[kk & 1]);
                glib::wg_fence();
                wgmma(d[0], A[kk & 1][0], desc + 2 * kk, j != begin || kk > 0), wgmma(d[1], A[kk & 1][1], desc + 2 * kk, j != begin || kk > 0);
                asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
                const bool more = kk < 3 || j + 1 < end;
                if (kk == 3 && more) glib::mbar_wait(full + 8 * ((j + 1) % NS), ((j + 1) / NS) & 1);
                if (more) read(j + (kk == 3), (kk + 1) & 3);
                if (more) decode(A[(kk + 1) & 1]);
                glib::wg_wait<0>();
                keep_d(), keep_a(A[kk & 1]);
                if (kk == 3) let_go(j);
            }
            if (j + 1 < end && (s + j + 1 - begin) % run == 0) set_aside<C>(d, aside, kept, true), kept = true;
        }
        if (kept) {
            set_aside<C>(d, aside, true, false);
            glib::bar_sync<128>(2 + wg);  // (the tile goes out by the same memory: every thread has its own part back)
        }
        // the tile's sums: several blocks' are added in the blocks' order by the last to come
        const int64_t top = (int64_t)p * S;
        const int64_t first = ((top + 1) * nb - 1) / all, fin = ((top + S) * nb - 1) / all;
        bool mine = true;
        if (first != fin) {
            const auto place = [&](int64_t b) { return parts + (2 * (b * CL + rank) + (cut(b) < top)) * (C::PART / 4); };
            float4* const at = place(me);
#pragma unroll
            for (int q = 0; q < NT / 4; q++) {
                const float* const v = &d[q / (NT / 8)][4 * (q % (NT / 8))];
                if (!C::FEW || 8 * (q % (NT / 8)) < M - p / G * NT) at[q * 128 * WG + tid] = make_float4(v[0], v[1], v[2], v[3]);
            }
            glib::bar_sync<128 * WG>(1);
            if (tid == 0) {
                const int before = glib::atom_inc_acq_rel(done + (int64_t)p * CL + rank);
                came = before == fin - first;
                if (came) done[(int64_t)p * CL + rank] = 0;
            }
            glib::bar_sync<128 * WG>(1);
            mine = came;
            if (mine) {
#pragma unroll
                for (int i = 0; i < 2 * F; i++) d[i / F][i % F] = 0.f;
                for (int64_t b = first; b <= fin; b++) {
                    const float4* const o = place(b);
#pragma unroll
                    for (int q = 0; q < NT / 4; q++) {
                        if (C::FEW && 8 * (q % (NT / 8)) >= M - p / G * NT) continue;
                        const float4 v = __ldcg(o + q * 128 * WG + tid);
                        float* const r = &d[q / (NT / 8)][4 * (q % (NT / 8))];
                        r[0] += v.x, r[1] += v.y, r[2] += v.z, r[3] += v.w;
                    }
                }
            }
        }
        if (mine) {
            const int g = p % G, t = p / G, o0 = ((g * CL + rank) * C::BLOCKS + wg * 2) * 64;
#pragma unroll
            for (int b = 0; b < 2; b++)
#pragma unroll
                for (int jn = 0; jn < NT / 8; jn++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int c = 0; c < 2; c++) out[(8 * jn + 2 * (lane & 3) + c) * 128 + 64 * b + 16 * w + (lane >> 2) + 8 * h] = __float2bfloat16_rn(d[b][4 * jn + 2 * h + c]);
            glib::bar_sync<128>(2 + wg);
#pragma unroll
            for (int i = 0; i < NT / 8; i++) {
                const int id = ct + 128 * i, m = t * NT + (id >> 4), o = o0 + (id & 15) * 8;
                if (m < M && o < O) *reinterpret_cast<uint4*>(Y + (int64_t)m * O + o) = reinterpret_cast<const uint4*>(out)[id];
            }
            glib::bar_sync<128>(2 + wg);
        }
    }
#else
    __trap();
#endif
}
}  // namespace dh

#define MANY_ROWS(NAME, EXACT, BITS, ROWS, CL, MOST, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__((dh::Form<EXACT, BITS, ROWS, CL, MOST>::THREADS), 1) manyrows##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run) { \
        static_assert(dh::Form<EXACT, BITS, ROWS, CL, MOST>::SHARED == SHARED_BYTES && dh::Form<EXACT, BITS, ROWS, CL, MOST>::THREADS == 384, "src/dense_hopper.rs `SHARED`"); \
        dh::many<dh::Form<EXACT, BITS, ROWS, CL, MOST>>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run); \
    }
MANY_ROWS(128l4, false, 4, 128, 1, 5, 194816)
MANY_ROWS(160l4, false, 4, 160, 1, 4, 201984)
MANY_ROWS(176l4, false, 4, 176, 2, 4, 218368)
MANY_ROWS(128l5, false, 5, 128, 1, 5, 205056)
MANY_ROWS(160l5, false, 5, 160, 1, 4, 210176)
MANY_ROWS(176l5, false, 5, 176, 2, 4, 226560)
MANY_ROWS(128l6, false, 6, 128, 1, 5, 215296)
MANY_ROWS(160l6, false, 6, 160, 1, 4, 218368)
MANY_ROWS(176l6, false, 6, 176, 2, 4, 198912)
MANY_ROWS(128l4h, true, 4, 128, 1, 5, 194816)
MANY_ROWS(160l4h, true, 4, 160, 1, 4, 201984)
MANY_ROWS(176l4h, true, 4, 176, 2, 4, 218368)

// A step's 17 to 64 rows, all of them rows that decode: tiles of 64 rows by 256 outputs and six stages, whatever the rows, so that a row's bits are its own at any number of them. Measured on an H100 PCIe beside tiles of 128 outputs, two blocks a
// processor, and of twice the stages. (One thread that orders copies of one kilobyte does not keep that GPU's memory busy; of two kilobytes and more, as here, it does.)
#define STEP_ROWS(NAME, EXACT, BITS, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__(384, 1) steprows##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run) { \
        static_assert(dh::Form<EXACT, BITS, 64, 1, 6>::SHARED == SHARED_BYTES && dh::Form<EXACT, BITS, 64, 1, 6>::THREADS == 384, "src/dense_hopper.rs `STEP_SHARED`"); \
        dh::many<dh::Form<EXACT, BITS, 64, 1, 6>>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run); \
    }
STEP_ROWS(l4, false, 4, 138496)
STEP_ROWS(l5, false, 5, 150784)
STEP_ROWS(l6, false, 6, 163072)
STEP_ROWS(l4h, true, 4, 138496)
