// The products of 1 to 16 rows on Hopper by the large matrices of the four-, five- and six-bit block layouts (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T, the matrix cut in equal shares over all of the GPU's processors.
//
// A block's work is tile.cu's: rows of x and weights both staged in shared memory a few stages ahead by asynchronous copies, the stages of the whole matrix shared out in equal runs, the weights unpacked just before their
// products (`rowtile::weights`, the same bits). What a tile is, and how many blocks a processor runs, follows humming (humming-kernels 0.1.20, https://github.com/vllm-project/humming: src/humming/tune/sm90_policies.py,
// include/humming/mma/wmma.cuh and include/humming/kernel/humming.cuh; Copyright Humming contributors; Apache License 2.0). Taken from it: a form of its own for up to 8 rows; 128 outputs by 128 columns a stage, eight warps, four
// of them along the columns, so that half as many blocks share an output as by 64 columns; two such blocks a processor where each has enough of the matrix; and the order of a launch that begins before the one before it has ended. Changed
// here:
// - The weights are the wide operand of the tensor-core instruction (16 outputs) and 8 rows of x the narrow one, in both forms. So up to 8 rows take half the instructions, and a row has the same bits in both: its products
//   are the same instructions on the same weights, whichever rows are beside it.
// - An output that several blocks share is added up in the blocks' order from places of their own, where humming adds under a lock or by atomics in the order they come: the same sum in every run. Nothing counts who is done
//   (`given`): a place holds what no sum is until its sum is there, so the last of the blocks reads the sums themselves until all are.

namespace fewrows {

using rowtile::Second;
constexpr uint32_t NONE = 0xFFFFFFFFu;  // what a place holds that has no sum: a number that is none, of a kind no sum gives (`sum_bits`). src/skinny.rs fills the places with it
constexpr uint32_t AT_ONCE = 4;         // the parts of an output that are read at once

// The sizes of a tile of HALVES times 8 rows by RBB row blocks (64 outputs each) and 128 columns, four warps along those, with NB turns of TURN stages in shared memory; in pieces of 16 bytes.
template <class Fmt, int HALVES, int RBB, int NB, int TURN> struct Tile {
    static constexpr int KW = 4, THREADS = 32 * RBB * KW, TM = 8 * HALVES;
    static constexpr int XR = 4 * KW, X = TM * XR;                                                                              // a row of x's columns of a stage, all of them
    static constexpr int SB = rowtile::Step<Fmt>::BYTES / 16, WR = 2 * KW * SB, W = RBB * WR, WN = (W + THREADS - 1) / THREADS;  // a step's codes, a row block's, all of them, copies a thread
    static constexpr int SR = 8 * KW, S = RBB * SR, STAGE = X + W + S;                                                          // a row block's scales, all of them
    static constexpr int STAGES = NB * TURN, AHEAD = 1 + (NB - 2) * TURN;  // the stages in shared memory, and those of them that are asked for before the first product
    static constexpr int MEET = KW * THREADS;                              // where the warps along the columns hand each other their sums of 8 rows
    static constexpr int SHARED = 16 * (STAGES * STAGE + MEET);
    static_assert(X <= THREADS && S <= THREADS);
};

// Two matrices of 8 by 8 values of 16 bits, which lie in shared memory a row of 16 bytes for each of the first 16 lanes: the rows' first eight columns and their next.
__device__ __forceinline__ void load_8_rows(uint32_t (&r)[2], uint32_t at) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(at));
#endif
}

// A sum that another block reads while this launch runs, and how that one reads it: past what a processor keeps of the memory for itself.
__device__ __forceinline__ uint32_t sum_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return b == NONE ? 0x7FFFFFFFu : b;
}
__device__ __forceinline__ void give(float4* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("st.relaxed.gpu.global.v4.b32 [%0], {%1,%2,%3,%4};\n" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
#endif
}
__device__ __forceinline__ uint4 given(const float4* p) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("ld.relaxed.gpu.global.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
#endif
    return v;
}

template <int WHICH> struct Part { static constexpr int OF = WHICH; };  // (what of a stage is copied, `copies` below: 1 its columns of x, 2 its weights, 3 both)

// K a multiple of 128, N of 64, M at most the tile's rows; the grid as many blocks as the processors or twice as many, and no more than stages. parts: two of the tile's sums a block, all of them NONE before and after. wide: y of
// floats, the sums as they are. early: as in tile.cu, the weights, then the wait, then x, y and parts. TWO: the products by `second` too, whose row blocks' groups are counted behind the first one's.
// The warps wait for each other once a turn of TURN stages.
template <class Fmt, int HALVES, int RBB, int NB, int TURN, bool TWO>
__device__ __forceinline__ void body(Fmt f, const unsigned short* __restrict__ x, unsigned short* __restrict__ y, int N, int K, int M, bool wide, float4* __restrict__ parts, bool early, const Second& second = Second{}) {
    using C = Tile<Fmt, HALVES, RBB, NB, TURN>;
    extern __shared__ int4 sh[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rb = warp % RBB, kw = warp / RBB, RB = N / 64, S = K / 128;
    const int G1 = (RB + RBB - 1) / RBB, G = G1 + (TWO ? (second.N / 64 + RBB - 1) / RBB : 0);
    // Whether a group is the second matrix's; its first row block there, and the row blocks of its matrix.
    const auto other = [&](int group) { return TWO && group >= G1; };
    const auto first_of = [&](int group) { return (other(group) ? group - G1 : group) * RBB; };
    const auto blocks_of = [&](int group) { return other(group) ? second.N / 64 : RB; };
    const uint32_t nb = gridDim.x, me = blockIdx.x, all = (uint32_t)(G * S);
    const auto cut = [&](uint32_t b) { return (int)(b * all / nb); };
    const int u0 = cut(me), u1 = cut(me + 1);
    if (u0 == u1) {
        if (early) earlier_done();  // (every block of a launch waits: the next launch's wait covers this launch, and by it the ones before)
        return;
    }
    int g = u0 / S, s = u0 - g * S;
    if (other(g)) rowtile::turn_to(f, second.base);

    // The copies: this thread's pieces of a stage, from places stepped on by a stage at a time.
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(sh);
    const int xr = tid / C::XR, xc = tid % C::XR, x_way = K / 8, w_way = K / 16 * C::SB, s_way = K / 32 * 8;
    const uint32_t x_to = base + 16 * (xr * C::XR + (xc ^ (xr & 7))), w_to = base + 16 * (C::X + tid), s_to = base + 16 * (C::X + C::W + tid);
    const int4 *const x4 = (const int4*)x, *const w4 = (const int4*)f.data, *const s4 = (const int4*)f.scales;
    int fu = u0, fs = s, fg = g, x_at = xr * x_way + xc + s * C::XR, w_at = first_of(g) * w_way + s * C::WR, s_at = (first_of(g) + tid / C::SR) * s_way + s * C::SR + tid % C::SR, w_d[C::WN];
    bool w_has[C::WN], s_has;
    const bool x_has = xr < (M < C::TM ? M : C::TM);
#pragma unroll
    for (int i = 0; i < C::WN; i++) w_d[i] = (tid + C::THREADS * i) / C::WR * w_way + (tid + C::THREADS * i) % C::WR;
    const auto group = [&]() {
#pragma unroll
        for (int i = 0; i < C::WN; i++) w_has[i] = tid + C::THREADS * i < C::W && first_of(fg) + (tid + C::THREADS * i) / C::WR < blocks_of(fg);
        s_has = tid < C::S && first_of(fg) + tid / C::SR < blocks_of(fg);
    };
    group();
    // The copies of the next stage to its place `to`: its columns of x (ROWS), its weights and their scales (WEIGHTS), or both.
    const auto copies = [&](uint32_t to, auto part) {
        constexpr bool ROWS = decltype(part)::OF & 1, WEIGHTS = decltype(part)::OF & 2;
        if (fu >= u1) return;
        if constexpr (ROWS) {
            if (x_has) glib::cp_async16(x_to + to, x4 + x_at, 16);
        }
        if constexpr (WEIGHTS) {
            const int4 *const w = other(fg) ? (const int4*)second.data : w4, *const sc = other(fg) ? (const int4*)second.scales : s4;
#pragma unroll
            for (int i = 0; i < C::WN; i++)
                if (w_has[i]) glib::cp_async16(w_to + to + 16 * i * C::THREADS, w + (w_at + w_d[i]), 16);
            if (s_has) glib::cp_async16(s_to + to, sc + s_at, 16);
        }
        fu++, x_at += C::XR, w_at += C::WR, s_at += C::SR;
        if (++fs == S) {
            fs = 0, fg++, x_at -= x_way, w_at += (RBB - 1) * w_way, s_at += (RBB - 1) * s_way;
            if (TWO && fg == G1) w_at = 0, s_at = tid / C::SR * s_way + tid % C::SR;  // (the second matrix's first stage)
            group();
        }
    };
    const auto wait = [&]() {
        glib::cp_wait<NB - 2>();
        __syncthreads();
    };

    // 16 outputs by 16 columns of weights, times 8 rows: a lane has the sums of outputs 8 v + g and rows 2 t and 2 t + 1 of them, g its group of four lanes and t its place there.
    uint32_t b[2][HALVES][2];
    typename Fmt::St st[2];
    float acc[HALVES][4][4];
    const auto zero = [&]() {
#pragma unroll
        for (int i = 0; i < HALVES * 16; i++) ((float*)acc)[i] = 0.f;
    };
    // (a lane's row of x and its piece of eight columns of a step, as the instruction that loads them lays them out: `load_8_rows`, or 16 rows at once)
    const int row = lane & (C::TM - 1), piece = 4 * kw + (HALVES == 2 ? lane >> 4 : (lane >> 3) & 1);
    const uint32_t x_rd = base + 16 * (row * C::XR + (piece ^ (row & 7))), x_rd1 = base + 16 * (row * C::XR + ((piece + 2) ^ (row & 7)));
    const uint8_t *const w_rd = (uint8_t*)sh + 16 * (C::X + rb * C::WR + 2 * kw * C::SB), *const s_rd = (uint8_t*)sh + 16 * (C::X + C::W + rb * C::SR + 8 * kw + (lane >> 2));
    const auto load = [&](int k, uint32_t at) {
        if constexpr (HALVES == 2) {
            uint32_t v[4];
            glib::ldmatrix_x4(v, (k ? x_rd1 : x_rd) + at);
            b[k][0][0] = v[0], b[k][0][1] = v[2], b[k][1][0] = v[1], b[k][1][1] = v[3];
        } else {
            load_8_rows(b[k][0], (k ? x_rd1 : x_rd) + at);
        }
        rowtile::load_codes(st[k], w_rd + at + 16 * C::SB * k, lane);
        if (k == 0) {
            const int4 c = *(const int4*)(s_rd + at);
            st[0].sc[0] = c.x, st[0].sc[1] = c.y, st[0].sc[2] = c.z, st[0].sc[3] = c.w;
        } else {
            st[1].sc[0] = st[0].sc[0], st[1].sc[1] = st[0].sc[1], st[1].sc[2] = st[0].sc[2], st[1].sc[3] = st[0].sc[3];
        }
    };
    const auto products = [&](int k) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t R[4];
            rowtile::weights(f, st[k], q, R);
            const uint32_t A[4] = {R[0], R[2], R[1], R[3]};  // (outputs 0 to 7 and 8 to 15 by the first eight columns, then by the next)
#pragma unroll
            for (int h = 0; h < HALVES; h++) glib::mma16816(acc[h][q], A, b[k][h][0], b[k][h][1]);
        }
    };
    float4* const meet = (float4*)(sh + C::STAGES * C::STAGE);
    const auto after = [](uint32_t at) { return at == 16 * C::STAGE * (C::STAGES - 1) ? 0 : at + 16 * C::STAGE; };
    // This lane's sums of 8 rows h of a group: outputs 16 kw to 16 kw + 15 of row block rb, two rows of two of them.
    const int mine = 2 * (lane & 3), out = 16 * kw + (lane >> 2);
    const auto put = [&](int group, int h, const float (&v)[4]) {
        const int block = first_of(group) + rb, n = other(group) ? second.N : N;
        if (block >= blocks_of(group)) return;
        unsigned short* const to = other(group) ? second.y : y;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int m = 8 * h + mine + (i & 1);
            if (m >= M) continue;
            const size_t at = (size_t)m * n + block * 64 + out + 8 * (i >> 1);
            if (wide) ((float*)to)[at] = v[i];
            else *(bf16*)(to + at) = f2b(v[i]);
        }
    };
    const auto place = [&](uint32_t of, int top) { return parts + (size_t)(2 * of + (cut(of) < top)) * HALVES * C::THREADS + tid; };

    zero();
    if (early) {
        const int x_0 = x_at, w_0 = w_at, s_0 = s_at;
#pragma unroll
        for (int i = 0; i < C::AHEAD; i++) copies(16 * C::STAGE * i, Part<2>());
        glib::cp_commit();
        earlier_done();
        next_may_begin();
        // (back to the block's first stage, for the same stages' columns of x)
        fu = u0, fs = s, fg = g, x_at = x_0, w_at = w_0, s_at = s_0;
        group();
#pragma unroll
        for (int i = 0; i < C::AHEAD; i++) {
            copies(16 * C::STAGE * i, Part<1>());
            if (i % TURN == 0) glib::cp_commit();  // (as below; the weights' copies were asked for before these, so that a wait for these is one for those too)
        }
    } else {
#pragma unroll
        for (int i = 0; i < C::AHEAD; i++) {
            copies(16 * C::STAGE * i, Part<3>());
            if (i % TURN == 0) glib::cp_commit();  // (the first turn is one stage, whatever a turn is: the first products wait for no more)
        }
    }
    wait();
    load(0, 0);
    uint32_t p = 0, before = 16 * C::STAGE * C::AHEAD;  // the stage that is read, and the first one that is free for the copies: their places
    int owed = -1;                                      // (the group whose sums this block adds up when its own work is done)
    for (int u = u0; u < u1;) {
        const uint32_t next = after(p);
        load(1, p);
        if ((u - u0) % TURN == 0) {
            // (this warp has all of the turn that ends here in its registers. The places that are filled are the turn's before it, which every warp had read when it came to the wait before this one)
#pragma unroll
            for (int i = 0; i < TURN; i++) copies(before, Part<3>()), before = after(before);
            glib::cp_commit();
            wait();
        }
        products(0);
        load(0, next);
        products(1);
        p = next, u++;
        if (++s < S && u < u1) continue;

        // This block's part of the group is done. The four warps along the columns meet in shared memory, 8 rows at a time, and each adds up 16 outputs of its row block, always in the order of their columns.
        const int top = g * S;
        const bool whole = top >= u0 && s == S;
#pragma unroll
        for (int h = 0; h < HALVES; h++) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; i++) meet[(4 * i + kw) * 32 * RBB + rb * 32 + lane] = make_float4(acc[h][i][0], acc[h][i][1], acc[h][i][2], acc[h][i][3]);
            __syncthreads();
            float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 o = meet[(4 * kw + i) * 32 * RBB + rb * 32 + lane];
                v[0] += o.x, v[1] += o.y, v[2] += o.z, v[3] += o.w;
            }
            if (whole) put(g, h, v);
            else if (8 * h + mine < M) give(place(me, top) + h * C::THREADS, sum_bits(v[0]), sum_bits(v[1]), sum_bits(v[2]), sum_bits(v[3]));
        }
        // A group that several blocks share is added up by the last of them in the grid's order. Its own part of the group is the first thing it does, and the others' the last thing they do: so it goes on, and adds when its work is done.
        // It waits for blocks before it in the grid alone, which have begun when it has.
        if (!whole && s == S) owed = g;
        zero();
        if (s == S) {
            s = 0, g++;
            if (TWO && g == G1) rowtile::turn_to(f, second.base);
        }
    }
    if (owed < 0) return;
    const int top = owed * S;
    const uint32_t first = ((uint32_t)(top + 1) * nb - 1) / all;  // (this block is the last)
#pragma unroll
    for (int h = 0; h < HALVES; h++) {
        if (8 * h + mine >= M) continue;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (uint32_t of = first; of <= me; of += AT_ONCE) {
            uint4 o[AT_ONCE];
#pragma unroll
            for (uint32_t q = 0; q < AT_ONCE; q++) o[q] = of + q <= me ? given(place(of + q, top) + h * C::THREADS) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (uint32_t q = 0; q < AT_ONCE; q++) {
                if (of + q > me) continue;
                float4* const at = place(of + q, top) + h * C::THREADS;
                while (o[q].x == NONE || o[q].y == NONE || o[q].z == NONE || o[q].w == NONE) o[q] = given(at);
                give(at, NONE, NONE, NONE, NONE);  // (as the next product wants it)
                v[0] += __uint_as_float(o[q].x), v[1] += __uint_as_float(o[q].y), v[2] += __uint_as_float(o[q].z), v[3] += __uint_as_float(o[q].w);
            }
        }
        put(owed, h, v);
    }
}

}  // namespace fewrows

// 8 rows and 16 by 128 outputs and 128 columns, six stages: turns of two, but for 16 rows of the six-bit layout, whose stages leave no room for that in half a processor's shared memory (five there, one a turn). The bits are the same
// however many there are. src/skinny.rs has their shared memory's bytes (`few_shared`), which these assertions hold it to.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define FEW_BODY(FMT, HALVES, NB, TURN, SHARED_) \
    static_assert(fewrows::Tile<rowtile::FMT, HALVES, 2, NB, TURN>::SHARED == SHARED_, "few_shared"); \
    fewrows::body<rowtile::FMT, HALVES, 2, NB, TURN, false>(rowtile::of((const rowtile::FMT*)nullptr, data, scales, base), x, y, N, K, M, wide != 0, (float4*)parts, early != 0);
#define FEW_TWO_BODY(FMT, HALVES, NB, TURN) \
    fewrows::body<rowtile::FMT, HALVES, 2, NB, TURN, true>(rowtile::of((const rowtile::FMT*)nullptr, data, scales, base), x, y, N, K, M, false, (float4*)parts, early != 0, fewrows::Second{data2, scales2, base2, y2, N2});
#else
#define FEW_BODY(FMT, HALVES, NB, TURN, SHARED_)
#define FEW_TWO_BODY(FMT, HALVES, NB, TURN)
#endif
#define FEW_ROWS(NAME, FMT, HALVES, NB, TURN, SHARED_) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME(const unsigned char* data, const unsigned char* scales, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide, float* parts, int early) { \
        FEW_BODY(FMT, HALVES, NB, TURN, SHARED_) \
    }
FEW_ROWS(fewrows1l4, Int4, 1, 3, 2, 83968)
FEW_ROWS(fewrows1l5, Int5, 1, 3, 2, 96256)
FEW_ROWS(fewrows1l6, Int6, 1, 3, 2, 108544)
FEW_ROWS(fewrows1l4h, Int4H2, 1, 3, 2, 83968)
FEW_ROWS(fewrows2l4, Int4, 2, 3, 2, 96256)
FEW_ROWS(fewrows2l5, Int5, 2, 3, 2, 108544)
FEW_ROWS(fewrows2l6, Int6, 2, 5, 1, 103424)
FEW_ROWS(fewrows2l4h, Int4H2, 2, 3, 2, 96256)
#undef FEW_ROWS
#undef FEW_BODY
// The same over two matrices that multiply the same rows (`rowtile::Second`, tile.cu `PAIR_ROWS`: why, and from where).
#define FEW_TWO(NAME, FMT, HALVES, NB, TURN) \
    extern "C" __global__ void __launch_bounds__(256, 2) NAME(const unsigned char* data, const unsigned char* scales, const unsigned char* data2, const unsigned char* scales2, const unsigned short* x, unsigned short* y, unsigned short* y2, int N, \
                                                              int N2, int K, int M, unsigned base, unsigned base2, float* parts, int early) { \
        FEW_TWO_BODY(FMT, HALVES, NB, TURN) \
    }
FEW_TWO(fewpair1l4, Int4, 1, 3, 2)
FEW_TWO(fewpair1l5, Int5, 1, 3, 2)
FEW_TWO(fewpair1l6, Int6, 1, 3, 2)
FEW_TWO(fewpair1l4h, Int4H2, 1, 3, 2)
FEW_TWO(fewpair2l4, Int4, 2, 3, 2)
FEW_TWO(fewpair2l5, Int5, 2, 3, 2)
FEW_TWO(fewpair2l6, Int6, 2, 5, 1)
FEW_TWO(fewpair2l4h, Int4H2, 2, 3, 2)
#undef FEW_TWO
#undef FEW_TWO_BODY
