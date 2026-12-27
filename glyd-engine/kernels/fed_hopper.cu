// The product of 17 to 128 rows by a whole matrix on Hopper (sm_90a), by wgmma, on the four-, five- and six-bit block layouts (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T. Included by engine.cu after dense_hopper.cu and
// step_hopper.cu, whose instruction, scales and weights it takes; src/dense_hopper.rs launches it (`FedTiles`).
//
// After humming (humming-kernels 0.1.21, https://github.com/vllm-project/humming; Copyright Humming contributors; Apache License 2.0: include/humming/kernel/humming_ws.cuh, src/humming/tune/sm90_policies.py `dense_small_wna16`
// and src/humming/config/mma.py). Taken from it: tiles of the pass's rows by 128 outputs, two blocks a processor, each of one warpgroup that multiplies and one of which a thread feeds it; and the registers shared out between the
// two. Changed here:
// - the weights in our packs' own steps, no second order of them stored;
// - two rings in shared memory, one of the rows' stages and one of the weights', which is a stage longer in the tiles of more than 64 rows: the rows come from the L2 and the weights from memory, which is further away;
// - the loops over the stages written out once for each place of the rings, as there, in the tiles of up to 64 rows alone: past them it took more time than it saved;
// - the first weights asked for before the launch before this one has ended (`earlier_done`, engine.cu), as few_rows.cu does;
// - a tile that several blocks share is added up in fp32 and in the blocks' order, where humming adds each block's part to the outputs as they come. A block has the tiles of its share from the last to the first. So the tile it
//   only begins is done before all others, and the one it ends comes last: where two blocks share a tile, as with most of a large matrix, the first one's part has long been written when the second one adds it to the sums in its
//   registers, whose own part goes nowhere;
// - sums begun anew every `run` stages (`dh::set_aside`).
// - an LM head's sums leave as they are, a float each (WIDE).
//
// A row has the same bits beside any number of rows, in every tile of these: the matrix is cut alike for all of them, by its own size and the GPU's processors, and a row's sum has one order.

namespace dh {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define DH_RM "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47"
#define DH_DM "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
DH_WGMMA(96, DH_RA ", " DH_RM, DH_DA DH_COMMA DH_DM, "%48", "%49", "%50", "%51", "%52", "%53")
#endif
}  // namespace dh

namespace fed {
// ROWS rows of x by 128 outputs, two row blocks of 64. EXACT and BITS as `dh::Form`.
template <bool EXACT_, int BITS_, int ROWS_> struct Form {
    static constexpr bool EXACT = EXACT_;
    static constexpr int BITS = BITS_, ROWS = ROWS_, STEP = 128 * BITS, HIGH = 128 * (BITS - 4);              // (as there: a step's bytes, 16 columns of 64 outputs, and those of them above a code's low four bits)
    static constexpr int CODES = 4 * STEP, WEIGHTS = CODES + 2 * 128, X = ROWS * 128, OUT = ROWS * 128 * 2;  // a stage's bytes: a row block's codes, those and its scales, the rows' columns; and a tile's in bf16
    // The stages of the rows and of the weights that lie there. (Longer rings of weights, as many as there was room for, were the slower ones on an H100, whether the weights lay in the L2 or not.)
    // WRITTEN: the loops over the stages have one behind the other for each place of the rings, which are then as long as each other, so that a stage's places are known when it is compiled. Else they have one, its places reckoned.
    static constexpr bool WRITTEN = ROWS <= 64;
    static constexpr int BARS = 256, NX = ROWS > 96 ? 3 : 4, NW = WRITTEN ? NX : NX + 1;
    static constexpr int SHARED = 1024 + NX * X + NW * 2 * WEIGHTS + OUT + BARS;
    static constexpr int THREADS = 256, FEEDS = 40, USES = 216;  // (a thread of the 512 has 128 registers when the launch begins)
    static constexpr int F = ROWS / 2, PART = ROWS * 128;        // a thread's sums of a row block; a block's, floats
    static_assert(128 * FEEDS + 128 * USES <= 128 * THREADS, "the multiplying warps would wait for registers for ever");
    static_assert(!EXACT || BITS == 4);
    static_assert(8 * (NX + 2 * NW) <= BARS && X % 1024 == 0 && 2 * SHARED <= 227 * 1024);
};

// K a multiple of 64, N of 64, M from 1 to ROWS. Y [M, N] in bf16; WIDE: floats, the sums that the other rounds. `parts`: two of a block's sums for each block; `done`: a count for each tile, 0 before and after. `run`: the stages
// after which a sum is begun anew.
template <class C, bool WIDE = false>
__device__ __forceinline__ void tile(const CUtensorMap& xmap, const uint8_t* data, const uint8_t* scales, uint32_t base_exponent, __nv_bfloat16* Y, int O, int K, int M, float4* parts, int* done, int run) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int NX = C::NX, NW = C::NW, F = C::F, NQ = C::ROWS / 4;  // (NQ: a thread's sums, in fours)
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const uint32_t raw = (uint32_t)__cvta_generic_to_shared(smem_raw), base = (raw + 1023) & ~1023u;
    constexpr uint32_t words_at = NX * C::X, out_at = words_at + NW * 2 * C::WEIGHTS;
    const uint32_t rows_in = base + out_at + C::OUT, words_in = rows_in + 8 * NX, freed = words_in + 8 * NW;  // (the barriers: a stage's rows are there, its weights are, and all of it was read)
    uint8_t* const sm = smem_raw + (base - raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int RB = O / 64, G = (RB + 1) / 2, S = K / 64;
    const uint32_t all = (uint32_t)G * S, nb = gridDim.x, me = blockIdx.x;  // (`all` times `nb` fits 32 bits: `run_step`)
    const auto cut = [&](uint32_t b) { return b * all / nb; };
    // This block's stages: from stage `s0` of tile `p0` to before stage `end` of tile `last`, those of the last tile first.
    const uint32_t u0 = cut(me), u1 = cut(me + 1);
    const int n = (int)(u1 - u0), p0 = (int)(u0 / S), s0 = (int)(u0 - (uint32_t)p0 * S), last = (int)((u1 - 1) / S), end = (int)(u1 - (uint32_t)last * S);
    const auto from = [&](int p) { return p == p0 ? s0 : 0; };
    const auto to = [&](int p) { return p == last ? end : S; };
    if (tid == 0) {
#pragma unroll 1
        for (int i = 0; i < NX + 2 * NW; i++) glib::mbar_init(rows_in + 8 * i, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (warp >= 4) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(C::FEEDS));
        if (tid != 128) return;
        struct Next {
            int p, s, end, place;
        };
        Next w = {last, from(last), end, 0}, x = w;  // the stage whose weights are asked for next, and the one whose rows are
        const auto on = [&](Next& a, int places) {
            if (++a.place == places) a.place = 0;
            if (++a.s == a.end) a.p--, a.s = from(a.p), a.end = S;
        };
        const auto weights = [&](const int a) {
            const uint32_t at = base + words_at + a * 2 * C::WEIGHTS, bar = words_in + 8 * a;
            glib::mbar_expect_tx(bar, 2 * C::WEIGHTS);
#pragma unroll
            for (int r = 0; r < 2; r++) {
                const int64_t stage = (int64_t)min(2 * w.p + r, RB - 1) * S + w.s;  // (past the matrix: its last row block, whose sums are not written)
                glib::bulk_g2s(at + r * C::WEIGHTS, data + stage * C::CODES, C::CODES, bar);
                glib::bulk_g2s(at + r * C::WEIGHTS + C::CODES, scales + stage * 256, 256, bar);
            }
            on(w, NW);
        };
        const auto rows = [&](const int a) {
            const uint32_t bar = rows_in + 8 * a;
            glib::mbar_expect_tx(bar, C::X);
            glib::tma_2d(base + a * C::X, &xmap, x.s * 64, 0, bar);
            on(x, NX);
        };
        // The weights, which no kernel of a step writes; then the wait for the launch before this one; then what that one may have written.
#pragma unroll 1
        for (int j = min(n, NW); j > 0; j--) weights(w.place);
        earlier_done();
        next_may_begin();
#pragma unroll 1
        for (int j = min(n, NX); j > 0; j--) rows(x.place);
        // (a stage's rows and its weights are let go together, so the place of stage j's weights and that of the rows of the stage NW - NX before it are free at once)
        int j = NW, turn = 0;
        const auto feed = [&](const int a, const int r) {  // (into place `a` of the weights and `r` of the rows; whether there was another stage)
            if (j >= n + NW - NX) return false;
            glib::mbar_wait(freed + 8 * a, turn);
            if (a + 1 == NW) turn ^= 1;
            if (j < n) weights(a);
            rows(r);
            j++;
            return true;
        };
        if constexpr (C::WRITTEN) {
#pragma unroll 1
            while (dh::in_turn([&](const auto a) { return feed(a, a); }, std::make_integer_sequence<int, NX>())) {}
        } else {
            int a = 0;
#pragma unroll 1
            while (feed(a, x.place))
                if (++a == NW) a = 0;
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(C::USES));
    const uint32_t twice = base_exponent * 0x00010001u;
    float d[2][F];
    uint32_t A[2][2][2][4];  // the weights of two halves of a stage: [half][16 columns][row block]
    const auto keep_d = [&]() {
#pragma unroll
        for (int i = 0; i < 2 * F; i++) asm volatile("" : "+f"(d[i / F][i % F])::"memory");
    };
    const auto keep_a = [&](uint32_t (&a)[2][2][4]) {
#pragma unroll
        for (int i = 0; i < 16; i++) asm volatile("" : "+r"(a[i >> 3][i >> 2 & 1][i & 3])::"memory");
    };
    int xp = 0, xt = 0, wp = 0, wt = 0;  // the present stage's places in the two rings, and the parity of the barriers there
    const auto there = [&](const int xp, const int wp) { glib::mbar_wait(words_in + 8 * wp, wt), glib::mbar_wait(rows_in + 8 * xp, xt); };
    // The weights of half a stage's columns (k: which) of this warp's outputs.
    const auto decode = [&](int k, uint32_t (&a)[2][2][4], const int wp) {
        uint32_t lo[2][2], hi[2][2], sc[2];
#pragma unroll
        for (int b = 0; b < 2; b++) {
            const uint8_t* const at = sm + words_at + (2 * wp + b) * C::WEIGHTS;
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint8_t* const p = at + (2 * k + i) * C::STEP;
                lo[b][i] = *reinterpret_cast<const uint32_t*>(p + C::HIGH + (warp >> 1) * 256 + lane * 8 + (warp & 1) * 4), hi[b][i] = 0;
                if constexpr (C::BITS == 5) hi[b][i] = reinterpret_cast<const uint32_t*>(p)[lane] >> (4 * warp);
                if constexpr (C::BITS == 6) hi[b][i] = reinterpret_cast<const uint32_t*>(p)[lane + 32 * (warp >> 1)] >> (8 * (warp & 1));
            }
            sc[b] = *reinterpret_cast<const uint32_t*>(at + C::CODES + k * 128 + (lane >> 2) * 16 + warp * 4);
        }
#pragma unroll
        for (int b = 0; b < 2; b++) {
            dh::Scales scale;
            scale.template set<C::EXACT>(sc[b], twice);
#pragma unroll
            for (int i = 0; i < 2; i++) st::eight<C>(lo[b][i], hi[b][i], scale, a[i][b]);
        }
    };
    const auto multiply = [&](uint32_t (&a)[2][2][4], int k, int more, const int xp) {  // (more: added to the sums there are)
        const uint64_t desc = glib::sw128_desc(base + xp * C::X) + 4 * k;
        keep_d(), keep_a(a);
        glib::wg_fence();
#pragma unroll
        for (int b = 0; b < 2; b++) dh::wgmma(d[b], a[0][b], desc, more), dh::wgmma(d[b], a[1][b], desc + 2, 1);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    };
    const auto let_go = [&](int place) {  // (one lane, behind products that all four warps have waited for)
        if (tid == 0) glib::mbar_arrive(freed + 8 * place);
    };
    __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(sm + out_at);
    float* const wide = reinterpret_cast<float*>(out);  // (WIDE: half as many values)
    int4* const aside = reinterpret_cast<int4*>(out) + tid;
#pragma unroll 1
    for (int p = last; p >= p0; p--) {
        int s = from(p), left = to(p) - s, more = 0, read = -1;  // (read: the place of a stage whose products are all under way, or none)
        bool kept = false;                                       // whether a part of the tile's sums is set aside
        there(xp, wp);
        decode(0, A[0], wp);
        // The stage whose rows are at place xa and whose weights are at wa; whether the tile has another, whose weights are then made.
        const auto stage = [&](const int xa, const int wa) {
            multiply(A[0], 0, more, xa);
            glib::wg_wait<1>();
            keep_a(A[1]);
            if (read >= 0) let_go(C::WRITTEN ? (wa + NW - 1) % NW : read);
            decode(1, A[1], wa);
            multiply(A[1], 1, 1, xa);
            read = wa, more = 1, s++;
            wp = wa + 1 == NW ? 0 : wa + 1, xp = xa + 1 == NX ? 0 : xa + 1;
            if (wp == 0) wt ^= 1;
            if (xp == 0) xt ^= 1;
            if (--left == 0) return false;
            there(xp, wp);
            if ((s & run - 1) == 0) {  // (a division a stage is some twenty instructions: `run` is a power of two)
                glib::wg_wait<0>();
                keep_d();
                let_go(wa), read = -1;
                dh::set_aside<C>(d, aside, kept), kept = true;
            } else {
                glib::wg_wait<1>();
            }
            keep_a(A[0]);
            decode(0, A[0], wp);
            return true;
        };
        if constexpr (C::WRITTEN) {
            bool goes = true;
#pragma unroll 1
            while (goes && xp != 0) goes = stage(xp, xp);  // (a tile begins where the one before it ended)
#pragma unroll 1
            while (goes) goes = dh::in_turn([&](const auto a) { return stage(a, a); }, std::make_integer_sequence<int, NX>());
        } else {
#pragma unroll 1
            while (stage(xp, wp)) {}
        }
        glib::wg_wait<0>();
        keep_d();
        let_go(read);
        if (kept) {
            dh::set_aside_back<C>(d, aside);
            glib::bar_sync<128>(2);  // (the tile goes out by the same memory: every thread has its own part back)
        }
        // Who shares this tile. A block has two places for its part of a tile's sums, one for the tile that is its last and one for its first where that is another.
        // The blocks that have columns of this one, from the first to the last: only the block's own first tile and its last have others. `early`: the first began with other tiles, and goes on with them behind this one.
        const auto who = [&](uint32_t stage) { return ((stage + 1) * nb - 1) / all; };
        const uint32_t top = (uint32_t)p * S;
        const int64_t first = p == p0 && s0 > 0 ? who(top) : me, fin = p == last && end < S ? who(top + S - 1) : me;
        const bool early = p == p0 ? s0 > 0 && cut((uint32_t)first) < top : fin != me;  // (for all the others this tile is the only one, or the last to come)
        const int o0 = p * 128;
        if (first != fin) {
            const auto place = [&](int64_t b) { return parts + (2 * b + (b == first && early)) * (C::PART / 4) + tid; };
            int* const count = done + p;
            const bool two = early && fin == first + 1;
            if (!two || me == first) {
                float4* const at = place(me);
#pragma unroll
                for (int q = 0; q < NQ; q++) {
                    const float* const v = &d[q / (NQ / 2)][4 * (q % (NQ / 2))];
                    if (8 * (q % (NQ / 2)) < M) at[q * 128] = make_float4(v[0], v[1], v[2], v[3]);
                }
                glib::bar_sync<128>(2);
                if (tid == 0) glib::atom_inc_acq_rel(count);
                if (me == first && early) continue;
            }
            if (two) {
                // The second of two: the first one's part, which was that block's first work, to the sums in the registers.
                if (tid == 0) dh::arrived<false>(count, 1), *count = 0;
                glib::bar_sync<128>(2);
                const float4* const at = place(first);
                constexpr int B = 8;  // (as many of them at a time as leave the sums their registers)
#pragma unroll
                for (int g = 0; g < NQ / 2; g += B / 2) {
                    if (8 * g < M) {
                        float4 v[B];
#pragma unroll
                        for (int i = 0; i < B; i++) v[i] = __ldcg(at + ((i & 1) * (NQ / 2) + g + (i >> 1)) * 128);
#pragma unroll
                        for (int i = 0; i < B; i++) {
                            float* const r = &d[i & 1][4 * (g + (i >> 1))];
                            r[0] += v[i].x, r[1] += v[i].y, r[2] += v[i].z, r[3] += v[i].w;
                        }
                    }
                }
            } else {
                // All of them that have nothing else left, each a share. (A piece is eight rows by 64 outputs, and a thread's float4 of it two rows by two outputs.)
                const int sharers = (int)(fin - first) + 1, adders = sharers - early, nth = (int)(me - first) - early;
                if (tid == 0) dh::arrived<false>(count, sharers);
                glib::bar_sync<128>(2);
                const int pieces = 2 * ((M + 7) / 8), a = pieces * nth / adders, z = pieces * (nth + 1) / adders;
                const auto part = [&](int64_t b, int i) { return place(b) + ((i & 1) * (NQ / 2) + (i >> 1)) * 128; };
                const auto write = [&](int i, const float (&v)[4]) {
#pragma unroll
                    for (int u = 0; u < 4; u++) {
                        const int at = (i - a) * 512 + (2 * (lane & 3) + (u & 1)) * 64 + 16 * warp + (lane >> 2) + 8 * (u >> 1);
                        if constexpr (WIDE) wide[at] = v[u];  // (there are two adders or more, so a share is no more than half the pieces, and has room as floats)
                        else out[at] = __float2bfloat16_rn(v[u]);
                    }
                };
                if (sharers <= 2) dh::add_parts<8, 2>(a, z, first, fin, part, write);
                else dh::add_parts<4, 4>(a, z, first, fin, part, write);
                glib::bar_sync<128>(2);
                if (tid == 0 && glib::atom_inc_acq_rel(count) == sharers + adders - 1) *count = 0;  // (the last to have read them leaves the count as it was)
#pragma unroll 1
                for (int i = a; i < z; i++) {
                    const int m = 8 * (i >> 1) + (tid >> 4), o = o0 + 64 * (i & 1) + (tid & 15) * 4;
                    if (m >= M || o >= O) continue;
                    if constexpr (WIDE) *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y) + (int64_t)m * O + o) = reinterpret_cast<const float4*>(wide)[(i - a) * 128 + tid];
                    else *reinterpret_cast<uint2*>(Y + (int64_t)m * O + o) = reinterpret_cast<const uint2*>(out)[(i - a) * 128 + tid];
                }
                break;
            }
        }
        if constexpr (WIDE) {
            // (four bytes a sum, so the two row blocks go out one after the other by the memory that holds both in bf16)
#pragma unroll
            for (int b = 0; b < 2; b++) {
#pragma unroll
                for (int jn = 0; jn < F / 4; jn++)
#pragma unroll
                    for (int u = 0; u < 4; u++) wide[(8 * jn + 2 * (lane & 3) + (u & 1)) * 64 + 16 * warp + (lane >> 2) + 8 * (u >> 1)] = d[b][4 * jn + u];
                glib::bar_sync<128>(2);
#pragma unroll
                for (int i = 0; i < F / 4; i++) {
                    const int id = tid + 128 * i, m = id >> 4, o = o0 + 64 * b + (id & 15) * 4;
                    if (m < M && o < O) *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y) + (int64_t)m * O + o) = reinterpret_cast<const float4*>(wide)[id];
                }
                glib::bar_sync<128>(2);
            }
            continue;
        }
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int jn = 0; jn < F / 4; jn++)
#pragma unroll
                for (int u = 0; u < 4; u++) out[(8 * jn + 2 * (lane & 3) + (u & 1)) * 128 + 64 * b + 16 * warp + (lane >> 2) + 8 * (u >> 1)] = __float2bfloat16_rn(d[b][4 * jn + u]);
        glib::bar_sync<128>(2);
#pragma unroll
        for (int i = 0; i < F / 4; i++) {
            const int id = tid + 128 * i, m = id >> 4, o = o0 + (id & 15) * 8;
            if (m < M && o < O) *reinterpret_cast<uint4*>(Y + (int64_t)m * O + o) = reinterpret_cast<const uint4*>(out)[id];
        }
        glib::bar_sync<128>(2);
    }
#else
    __trap();
#endif
}
}  // namespace fed

#define FED_TILE(NAME, EXACT, BITS, ROWS, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__((fed::Form<EXACT, BITS, ROWS>::THREADS), 2) fedtile##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run) { \
        static_assert(fed::Form<EXACT, BITS, ROWS>::SHARED == SHARED_BYTES && fed::Form<EXACT, BITS, ROWS>::THREADS == 256, "src/dense_hopper.rs `FedTiles`"); \
        fed::tile<fed::Form<EXACT, BITS, ROWS>>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run); \
    }
FED_TILE(32l4, false, 4, 32, 44288)
FED_TILE(64l4, false, 4, 64, 68864)
FED_TILE(96l4, false, 4, 96, 98048)
FED_TILE(128l4, false, 4, 128, 101632)
FED_TILE(32l5, false, 5, 32, 48384)
FED_TILE(64l5, false, 5, 64, 72960)
FED_TILE(96l5, false, 5, 96, 103168)
FED_TILE(128l5, false, 5, 128, 105728)
FED_TILE(32l6, false, 6, 32, 52480)
FED_TILE(64l6, false, 6, 64, 77056)
FED_TILE(96l6, false, 6, 96, 108288)
FED_TILE(128l6, false, 6, 128, 109824)
FED_TILE(32l4h, true, 4, 32, 44288)
FED_TILE(64l4h, true, 4, 64, 68864)
FED_TILE(96l4h, true, 4, 96, 98048)
FED_TILE(128l4h, true, 4, 128, 101632)

// The same for an LM head's rows, y [M, N] of floats.
#define FED_HEAD(NAME, BITS, ROWS) \
    extern "C" __global__ void __launch_bounds__((fed::Form<false, BITS, ROWS>::THREADS), 2) fedhead##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        float* y, int N, int K, int M, float* parts, int* done, int run) { \
        fed::tile<fed::Form<false, BITS, ROWS>, true>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run); \
    }
FED_HEAD(32l4, 4, 32)
FED_HEAD(64l4, 4, 64)
FED_HEAD(32l5, 5, 32)
FED_HEAD(64l5, 5, 64)
FED_HEAD(32l6, 6, 32)
FED_HEAD(64l6, 6, 64)
