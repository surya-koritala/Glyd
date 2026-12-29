// The product of a step's 17 to 128 rows by a whole matrix on Hopper (sm_90a), by wgmma, on the four-, five- and six-bit block layouts (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T. Included by engine.cu after
// dense_hopper.cu, whose instruction and whose scales it takes; src/dense_hopper.rs launches it (`StepTiles`).
//
// After humming (humming-kernels 0.1.21, https://github.com/vllm-project/humming; Copyright Humming contributors; Apache License 2.0: include/humming/kernel/humming.cuh, include/humming/mma/wgmma.cuh and
// src/humming/tune/sm90_policies.py). Taken from it: tiles of as many rows as the pass needs, by 128 outputs; two blocks of 256 threads a processor; the main loop in which the threads that multiply fetch as well, a stage behind
// the one that is read, with one meeting of the whole block a stage; and the next weights unpacked while the present ones multiply. Changed here: the weights in our packs' own steps, no second order of them stored, each
// warpgroup's own by copies of 16 bytes, as tile.cu has them (the rows of x alone by a tensor map); a launch asks for its first weights before the launch before it has ended (`earlier_done`, engine.cu), as few_rows.cu
// does; a tile that several blocks share is added up in the blocks' order, by all of them that have nothing else left; and the order of a sum, which is one for every tile, as follows.
//
// ONE SUM FOR EVERY NUMBER OF ROWS. A row's bits must not hang on how many rows stand beside it, so all that a sum's rounding hangs on is a matter of the matrix and of the GPU's processors alone:
// - The matrix is shared out by groups of 256 outputs and stages of 64 columns, group after group, in equal runs, a run for each PAIR of blocks. The two of a pair have the same columns, one the first 128 outputs of each group, the
//   other the last. Where the tile has so many rows that a processor holds one block, that block makes one half behind the other, and the runs are the same.
// - Within a run a row's products are added in the columns' order, 16 at a time, for `run` stages; then the sum is begun anew from nothing, and the finished one is added, to nearest, to those before it. The tensor cores
//   round towards zero each time they add to a sum, so one of many inputs in a row leans towards zero, in step with their number.
// - The parts of the runs that share an output are added in the runs' order.

namespace st {
// ROWS rows of x by 128 outputs: two warpgroups, 64 outputs each. EXACT and BITS as `dh::Form`. A processor runs A_PROCESSOR blocks.
template <bool EXACT_, int BITS_, int ROWS_> struct Form {
    static constexpr bool EXACT = EXACT_;
    static constexpr int BITS = BITS_, ROWS = ROWS_, STEP = 128 * BITS, HIGH = 128 * (BITS - 4);  // (as there: a step's bytes, 16 columns of 64 outputs, and those of them above a code's low four bits)
    static constexpr int CODES = 4 * STEP, WEIGHTS = CODES + 2 * 128, X = ROWS * 128;             // a stage's bytes: a row block's codes, those and its scales, the rows' columns
    static constexpr int NS = 6;                                                                  // the stages in shared memory
    static constexpr int OUT = ROWS * 128;                                                        // a warpgroup's finished tile in bf16
    static constexpr int SHARED = 1024 + NS * (X + 2 * WEIGHTS) + 2 * OUT + 64;                   // (64: the barriers)
    static constexpr int THREADS = 256, F = ROWS / 2, PART = ROWS * 128;                          // a thread's sums; a block's, floats
    static constexpr int A_PROCESSOR = ROWS <= 64 ? 2 : 1, HALVES = 3 - A_PROCESSOR;              // the halves of a group that a block makes
    static_assert(!EXACT || BITS == 4);
    static_assert(8 * NS <= 64 && X % 1024 == 0 && SHARED * A_PROCESSOR <= 227 * 1024);
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// The eight weights of 16 columns that a lane holds, in wgmma's order, to the bit as `dh::weights` makes them but of their whole size; five instructions a pair of weights with exact scales, four with bf16 ones. (`step` takes exact weights from `dh::weights`, which has fewer for them.)
template <class C> __device__ __forceinline__ void eight(uint32_t lo, uint32_t hi, const dh::Scales& sc, uint32_t (&a)[4]) {
    constexpr int H = C::BITS - 4;
    constexpr uint32_t MIDDLE = 0xC300C300u | (0x00010001u << (C::BITS - 1)), MASK = ((1u << H) - 1) * 0x00010001u, ONE = 0x3F803F80u, NOTHING = 0x80008000u;
    const uint32_t h[2] = {__byte_perm(sc.hi, 0, 0x1010), __byte_perm(sc.hi, 0, 0x3232)}, l[2] = {__byte_perm(sc.rest, 0, 0x1010), __byte_perm(sc.rest, 0, 0x3232)};
#pragma unroll
    for (int r = 0; r < 4; r++) {
        uint32_t v = rowtile::masked(lo >> (4 * r), 0x000F000Fu, 0x43004300u);
        if constexpr (H > 0) v |= ((hi >> (H * r)) & MASK) << 4;
        const uint32_t code = sk_fma2(v, ONE, MIDDLE);
        a[(r & 1) * 2 + (r >> 1)] = sk_fma2(code, h[r >> 1], C::EXACT ? sk_fma2(code, l[r >> 1], NOTHING) : NOTHING);
    }
}
#endif

// K a multiple of 64, N of 64, M from 1 to ROWS; the grid A_PROCESSOR blocks a run. `parts`: two of a block's sums for each half of each run; `done`: a count for each half of a group, 0 before and after. `run`: the stages
// after which a sum is begun anew, a power of two.
template <class C>
__device__ __forceinline__ void step(const CUtensorMap& xmap, const uint8_t* data, const uint8_t* scales, uint32_t base_exponent, __nv_bfloat16* Y, int O, int K, int M, float4* parts, int* done, int run) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int NS = C::NS, F = C::F, HALVES = C::HALVES;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const uint32_t raw = (uint32_t)__cvta_generic_to_shared(smem_raw), base = (raw + 1023) & ~1023u, out_at = NS * (C::X + 2 * C::WEIGHTS), full = base + out_at + 2 * C::OUT;
    uint8_t* const sm = smem_raw + (base - raw);
    const int tid = threadIdx.x, wg = tid >> 7, ct = tid & 127, w = ct >> 5, lane = ct & 31;
    const uint32_t twice = (base_exponent + (C::EXACT ? dh::SMALLER : 0u)) * 0x00010001u, eighth = dh::an_eighth_less();
    const int RB = O / 64, G = (RB + 3) / 4, S = K / 64, all = G * S;
    const int nb = gridDim.x * HALVES / 2, me = blockIdx.x * HALVES / 2, half0 = HALVES == 2 ? 0 : blockIdx.x & 1;
    const auto cut = [&](int b) { return (int)((uint32_t)b * (uint32_t)all / (uint32_t)nb); };  // (`all` by `nb` is below 2^31: src/dense_hopper.rs `run_step`)
    const int u0 = cut(me), n = cut(me + 1) - u0, total = n * HALVES, p0 = u0 / S, s0 = u0 - p0 * S;

    // The weights' copies: two pieces of 16 bytes a thread, the second one of the codes too, of the scales behind them, or none. `src`: where a thread's pieces of the next stage lie, stage `fs` of group `fg`.
    const int second = 16 * (ct + 128), way = second < C::CODES ? C::CODES : 256;
    const uint8_t* src[2];
    int fg = p0, fs = s0;
    const auto turn = [&](int half) {
        const int64_t rows = (int64_t)min(fg * 4 + 2 * half + wg, RB - 1) * S + fs;  // (past the matrix: its last row block, whose sums are not written)
        const uint8_t* const codes = data + rows * C::CODES;
        src[0] = codes + 16 * ct, src[1] = second < C::CODES ? codes + second : scales + rows * 256 + (second - C::CODES);
    };
    turn(half0);
    // Stage `j` of a block's `total`, the next one, to its place; nothing past the last.
    const auto fetch = [&](int j, int place) {
        if (j < total) {
            const uint32_t to = base + NS * C::X + (2 * place + wg) * C::WEIGHTS + 16 * ct;
            glib::cp_async16(to, src[0], 16);
            if (second < C::WEIGHTS) glib::cp_async16(to + 2048, src[1], 16);
            src[0] += C::CODES, src[1] += way, fs++;
            if (HALVES == 2 && j + 1 == n) fg = p0, fs = s0, turn(1);
            else if (fs == S) fs = 0, fg++, turn(HALVES == 2 ? j + 1 > n : half0);
        }
        glib::cp_commit();
    };
    // Its rows' columns, which are stage `s` of a group's, by one thread.
    const auto columns = [&](int j, int place, int s) {
        if (tid == 0 && j < total) glib::mbar_expect_tx(full + 8 * place, C::X), glib::tma_2d(base + place * C::X, &xmap, s * 64, 0, full + 8 * place);
    };

    const auto keep_d = [&](float (&d)[F]) {
#pragma unroll
        for (int i = 0; i < F; i++) asm volatile("" : "+f"(d[i])::"memory");
    };
    const auto keep_a = [&](uint32_t (&a)[2][4]) {
#pragma unroll
        for (int i = 0; i < 8; i++) asm volatile("" : "+r"(a[i >> 2][i & 3])::"memory");
    };
    // The weights of half a stage's columns (k: which), two pieces of 16.
    const auto decode = [&](int place, int k, uint32_t (&a)[2][4]) {
        const uint8_t* const at = sm + NS * C::X + (2 * place + wg) * C::WEIGHTS;
        uint32_t lo[2], hi[2] = {0u, 0u};
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const uint8_t* const p = at + (2 * k + i) * C::STEP;
            lo[i] = *reinterpret_cast<const uint32_t*>(p + C::HIGH + (w >> 1) * 256 + lane * 8 + (w & 1) * 4);
            if constexpr (C::BITS == 5) hi[i] = reinterpret_cast<const uint32_t*>(p)[lane] >> (4 * w);
            if constexpr (C::BITS == 6) hi[i] = reinterpret_cast<const uint32_t*>(p)[lane + 32 * (w >> 1)] >> (8 * (w & 1));
        }
        const uint32_t two = *reinterpret_cast<const uint32_t*>(at + C::CODES + k * 128 + (lane >> 2) * 16 + w * 4);
        if constexpr (C::EXACT) {
            dh::Made<C> sc;
            sc.set(two, twice);
#pragma unroll
            for (int i = 0; i < 2; i++) dh::weights<C>(lo[i], hi[i], sc, eighth, a[i]);
        } else {
            dh::Scales sc;
            sc.template set<false>(two, twice);
#pragma unroll
            for (int i = 0; i < 2; i++) eight<C>(lo[i], hi[i], sc, a[i]);
        }
    };
    const auto multiply = [&](float (&d)[F], uint32_t (&a)[2][4], int place, int k, int more) {  // (more: added to the sums there are)
        const uint64_t desc = glib::sw128_desc(base + place * C::X) + 4 * k;
        keep_d(d), keep_a(a);
        glib::wg_fence();
        dh::wgmma(d, a[0], desc, more);
        dh::wgmma(d, a[1], desc + 2, 1);
        asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    };
    __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(sm + out_at + wg * C::OUT);
    // The sums of eight rows (piece i), of which a lane has two rows by two outputs, to `out` at `to`: a row's 64 outputs one after another.
    const auto lay = [&](int to, const float* v) {
#pragma unroll
        for (int u = 0; u < 4; u++) out[(8 * to + 2 * (lane & 3) + (u & 1)) * 64 + 16 * w + (lane >> 2) + 8 * (u >> 1)] = __float2bfloat16_rn(v[u]);
    };
    // The runs that have columns of group p's tiles: the first and the last of them.
    const auto shared_by = [&](int p, int& first, int& fin) { first = (int)(((uint32_t)(p * S + 1) * nb - 1) / (uint32_t)all), fin = (int)(((uint32_t)(p * S + S) * nb - 1) / (uint32_t)all); };
    // Where run b's sums of a tile of group p, half h, lie that several share. A run has two places a half, one for the tile it begins in and one for the tile it ends in where that is another: only the first run of a tile can
    // have begun before it.
    const auto place = [&](int b, int p, int h, int first) { return parts + (int64_t)(2 * (2 * b + h) + (b == first && cut(first) < p * S)) * (C::PART / 4); };
    const int pieces = (M + 7) / 8;  // (of eight rows, those there are)
    // The sums of the tile of group p, half h, whose columns are done here: to y, or where other runs have columns of it too, to this run's place.
    const auto finish = [&](const float (&d)[F], int p, int h) {
        int first, fin;
        shared_by(p, first, fin);
        if (first == fin) {
            const int o0 = (p * 4 + 2 * h + wg) * 64;
#pragma unroll
            for (int i = 0; i < C::ROWS / 8; i++) lay(i, &d[4 * i]);
            glib::bar_sync<128>(2 + wg);
#pragma unroll
            for (int i = 0; i < C::ROWS / 16; i++) {
                const int id = ct + 128 * i, m = id >> 3, o = o0 + (id & 7) * 8;
                if (m < M && o < O) *reinterpret_cast<uint4*>(Y + (int64_t)m * O + o) = reinterpret_cast<const uint4*>(out)[id];
            }
            glib::bar_sync<128>(2 + wg);
            return;
        }
        float4* const at = place(me, p, h, first) + tid;
#pragma unroll
        for (int i = 0; i < C::ROWS / 8; i++)
            if (i < pieces) at[i * C::THREADS] = make_float4(d[4 * i], d[4 * i + 1], d[4 * i + 2], d[4 * i + 3]);
        __syncthreads();
        if (tid == 0) glib::atom_inc_acq_rel(done + 2 * p + h);
    };
    // The tile that this run ends in, in half h, where several share it: added up by all the runs that end in it, some of the rows each. (A run that goes on behind the tile has other columns to do. This is behind both halves, for
    // then no run waits for another before it has given all of its own.)
    const auto add_up = [&](int h) {
        const int p = (u0 + n - 1) / S, o0 = (p * 4 + 2 * h + wg) * 64;
        int first, fin;
        shared_by(p, first, fin);
        if (first == fin) return;
        int* const count = done + 2 * p + h;
        const int sharers = fin - first + 1, adders = sharers - (cut(fin + 1) > p * S + S), nth = me - first;
        if (tid == 0) dh::arrived(count, sharers);
        __syncthreads();
        const int from = pieces * nth / adders, to = pieces * (nth + 1) / adders;
        const auto part = [&](int64_t b, int i) { return place((int)b, p, h, first) + i * C::THREADS + tid; };
        const auto write = [&](int i, const float (&v)[4]) { lay(i - from, v); };
        if (sharers <= 2) dh::add_parts<4, 2>(from, to, first, fin, part, write);
        else dh::add_parts<2, 4>(from, to, first, fin, part, write);
        __syncthreads();
        if (tid == 0 && glib::atom_inc_acq_rel(count) == sharers + adders - 1) *count = 0;  // (the last to have read them leaves the count as it was)
        for (int i = from; i < to; i++) {
            const int m = 8 * i + (ct >> 4), o = o0 + (ct & 15) * 4;
            if (m < M && o < O) *reinterpret_cast<uint2*>(Y + (int64_t)m * O + o) = reinterpret_cast<const uint2*>(out)[(i - from) * 128 + ct];
        }
        __syncthreads();
    };

    if (tid == 0) {
        for (int i = 0; i < NS; i++) glib::mbar_init(full + 8 * i, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    // The weights, which no kernel of a step writes; then the wait for the launch before this one; then what that one may have written.
#pragma unroll
    for (int i = 0; i < NS - 1; i++) fetch(i, i);
    earlier_done();
    next_may_begin();
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NS - 1; i++) columns(i, i, (s0 + i % n) % S);
    glib::cp_wait<NS - 2>();
    __syncthreads();
    int J = 0, at = 0, turns = 0;  // the stage of both halves, its place, and the parity of the place's barrier
    // Behind a stage's products: every thread has seen its copies of the next stage arrive, and both warpgroups are done with the stage before the one just read, whose place is the next to fill.
    const auto refill = [&]() {
        glib::cp_wait<NS - 3>();
        __syncthreads();
        const int j = J + NS - 2, place = at >= 2 ? at - 2 : at + NS - 2, s = fs;
        fetch(j, place), columns(j, place, s);
    };
#pragma unroll 1
    for (int h = half0; h < half0 + HALVES; h++) {
#pragma unroll 1
        for (int j = 0, p = p0, s = s0; j < n; p++, s = 0) {
            int left = min(S - s, n - j);  // the tile's stages that are this block's
            j += left;
            float d[F], e[F];   // the sums that are added to, and the finished ones of the tile's columns before those
            bool kept = false;  // (whether e has any)
            uint32_t A[2][2][4];
            decode(at, 0, A[0]);
#pragma unroll 1
            while (true) {
                int here = min(left, run - (s & (run - 1))), more = 0;  // those until its sums are begun anew
                left -= here, s += here;
#pragma unroll 1
                while (true) {
                    glib::mbar_wait(full + 8 * at, turns);
                    multiply(d, A[0], at, 0, more);
                    glib::wg_wait<1>();
                    keep_a(A[1]);
                    decode(at, 1, A[1]);
                    multiply(d, A[1], at, 1, 1);
                    J++, at++, more = 1;
                    if (at == NS) at = 0, turns ^= 1;
                    if (--here == 0) break;
                    glib::wg_wait<1>();
                    keep_a(A[0]);
                    refill();
                    decode(at, 0, A[0]);
                }
                glib::wg_wait<0>();
                keep_d(d), keep_a(A[0]);
                if (J < total) refill();
                if (left == 0) break;
#pragma unroll
                for (int i = 0; i < F; i++) e[i] = kept ? e[i] + d[i] : d[i];
                kept = true;
                decode(at, 0, A[0]);
            }
            if (kept)
#pragma unroll
                for (int i = 0; i < F; i++) d[i] = e[i] + d[i];
            finish(d, p, h);
        }
    }
#pragma unroll 1
    for (int h = half0; h < half0 + HALVES; h++) add_up(h);
#else
    __trap();
#endif
}
}  // namespace st

#define STEP_TILE(NAME, EXACT, BITS, ROWS, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__(256, (st::Form<EXACT, BITS, ROWS>::A_PROCESSOR)) steptile##NAME(const __grid_constant__ CUtensorMap xmap, const unsigned char* data, const unsigned char* scales, unsigned base, \
        unsigned short* y, int N, int K, int M, float* parts, int* done, int run) { \
        static_assert(st::Form<EXACT, BITS, ROWS>::SHARED == SHARED_BYTES && st::Form<EXACT, BITS, ROWS>::THREADS == 256, "src/dense_hopper.rs `StepTiles`"); \
        st::step<st::Form<EXACT, BITS, ROWS>>(xmap, data, scales, base, (__nv_bfloat16*)y, N, K, M, (float4*)parts, done, run); \
    }
STEP_TILE(32l4, false, 4, 32, 61504)
STEP_TILE(64l4, false, 4, 64, 94272)
STEP_TILE(128l4, false, 4, 128, 159808)
STEP_TILE(32l5, false, 5, 32, 67648)
STEP_TILE(64l5, false, 5, 64, 100416)
STEP_TILE(128l5, false, 5, 128, 165952)
STEP_TILE(32l6, false, 6, 32, 73792)
STEP_TILE(64l6, false, 6, 64, 106560)
STEP_TILE(128l6, false, 6, 128, 172096)
STEP_TILE(32l4h, true, 4, 32, 61504)
STEP_TILE(64l4h, true, 4, 64, 94272)
STEP_TILE(128l4h, true, 4, 128, 159808)
