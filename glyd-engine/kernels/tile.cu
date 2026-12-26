// The products of 17 to 64 rows, and on Hopper of 1 to 16, on the four-, five- and six-bit block layouts and on Hopper the lossless 12-bit one (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T, the matrix cut in equal shares over all of the GPU's processors.
//
// After Marlin, vLLM's kernel for such products: csrc/quantization/marlin/marlin_template.h and marlin.cu of https://github.com/vllm-project/vllm, Apache License 2.0, Copyright (C) Marlin.2024 Elias Frantar,
// modified by Neural Magic, adapted from https://github.com/IST-DASLab/marlin. Taken from it: a block a processor; rows of x and weights both staged in shared memory a few stages ahead by asynchronous
// copies; every warp unpacking the weights it multiplies; the warps along the columns meeting in shared memory; the order of a stage's loads, copies, barrier and products; the places of x in shared memory that
// keep its reads out of each other's banks; and the mask and the exponent of a code in one instruction. Changed here: the weights in our packs' own steps, no second order of them stored; three widths and
// two forms of scale by one source; the tile's sides as parameters; a block's share one run of copies that goes on where a tile ends; and a tile that several blocks share added up from places of their own in the
// blocks' order, where Marlin adds under locks: the same sum in every run.
//
// A stage is 32 KW columns (KW warps of two steps, a run of scales each) of RBB row blocks of 64 outputs. The stages of all the matrix, row blocks first to last and columns within them, are shared out in equal
// runs: which ones a block has is a matter of the matrix and the GPU's processors, never of the rows of x, so that a row has the same bits in any product by the same kernel: beside 16 others and beside 63.
//
// The warps wait for each other once a turn: a stage, or two (TURN), so that the wait is paid for once for twice the products. The stages are shared out one by one either way.

namespace rowtile {

constexpr uint32_t AT_ONCE = 4;  // the parts of a tile that are read at once

template <class Fmt> struct Step;  // the bytes of a step's codes: 16 columns of 64 outputs (the scales: 128 bytes a pair of steps)
template <> struct Step<glib::Int4> { static constexpr int BYTES = 512; };
template <> struct Step<glib::Int4H> { static constexpr int BYTES = 512; };
struct Int4H2 : glib::Int4H {};  // glib::Int4H, its weights made another way (`weights` below): the same bits
template <> struct Step<Int4H2> { static constexpr int BYTES = 512; };
template <> struct Step<glib::Int5> { static constexpr int BYTES = 640; };
template <> struct Step<glib::Int6> { static constexpr int BYTES = 768; };

// The lossless 12-bit layout (glib::Nib), whose weights are the release's to the bit: a step's codes of the weights' high bytes, then their low bytes as they are. The few weights whose high byte has no code are exceptions, a
// step's run of them from exc_base[step] on, which a warp has in shared memory with its stage: up to EXC bytes for its two steps, and where there are more it reads them from global memory.
struct Lossless {
    const unsigned char* data;
    const uint32_t* exc;
    const int32_t* exc_base;
    uint32_t hb4;  // (the high bytes' base, in each byte)
    static constexpr int EXC = 512;
    struct St {
        uint32_t low[8], high[8];
    };
};
template <> struct Step<Lossless> { static constexpr int BYTES = 1536; };

// A lane's words of a step whose codes are at p.
__device__ __forceinline__ void load_codes(glib::Int4::St& st, const uint8_t* p, int lane) {
    const uint2 *l = (const uint2*)p + lane, a = l[0], b = l[32];
    st.lo[0] = a.x, st.lo[1] = a.y, st.lo[2] = b.x, st.lo[3] = b.y;
}
__device__ __forceinline__ void load_codes(glib::Int5::St& st, const uint8_t* p, int lane) {
    const uint2 *l = (const uint2*)(p + 128) + lane, a = l[0], b = l[32];
    st.hi = ((const uint32_t*)p)[lane];
    st.lo[0] = a.x, st.lo[1] = a.y, st.lo[2] = b.x, st.lo[3] = b.y;
}
__device__ __forceinline__ void load_codes(glib::Int6::St& st, const uint8_t* p, int lane) {
    const uint2 *l = (const uint2*)(p + 256) + lane, a = l[0], b = l[32];
    st.hi[0] = ((const uint32_t*)p)[lane], st.hi[1] = ((const uint32_t*)p)[lane + 32];
    st.lo[0] = a.x, st.lo[1] = a.y, st.lo[2] = b.x, st.lo[3] = b.y;
}

// A lane's words of a step of the lossless layout whose codes are at p: its low bytes and its high ones, four a word, with the step's exceptions, entries `from` to `to` of the matrix's (`copy`: shared memory from entry `at` on;
// at < 0: read from global memory). `scratch`: the warp's 256 words, zero before and after, by which the lanes hand each other the exceptions, 32 of them at a time.
__device__ __forceinline__ void load_lossless(Lossless::St& st, const Lossless& f, const uint8_t* p, int from, int to, const uint32_t* copy, int at, int lane, uint32_t* scratch) {
    const uint4 *l = (const uint4*)p + lane, c = l[0], a = l[32], b = l[64];
    const uint32_t codes[4] = {c.x, c.y, c.z, c.w};
    st.low[0] = a.x, st.low[1] = a.y, st.low[2] = a.z, st.low[3] = a.w, st.low[4] = b.x, st.low[5] = b.y, st.low[6] = b.z, st.low[7] = b.w;
#pragma unroll
    for (int i = 0; i < 8; i++) st.high[i] = glib::Nib::high1(codes[i >> 1], f.hb4, i & 1);
    if (to > from) {
        for (int k = from + lane; k < to; k += 32) {
            const uint32_t x = at >= 0 ? copy[k - at] : __ldg(f.exc + k), i = x & 31;
            ((uint8_t*)scratch)[(((x >> 5) & 31) * 8 + (i >> 2)) * 4 + (i & 3)] = (uint8_t)(x >> 16);
        }
        __syncwarp();
        uint4* const mine = (uint4*)(scratch + 8 * lane);
        const uint4 u = mine[0], v = mine[1];
        st.high[0] ^= u.x, st.high[1] ^= u.y, st.high[2] ^= u.z, st.high[3] ^= u.w, st.high[4] ^= v.x, st.high[5] ^= v.y, st.high[6] ^= v.z, st.high[7] ^= v.w;
        mine[0] = mine[1] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();
    }
}

// (v & mask) | top in one instruction: with the two constants in registers, as the compiler would take two instructions to save the registers.
__device__ __forceinline__ uint32_t masked(uint32_t v, uint32_t mask, uint32_t top) {
#if defined(__HIP_PLATFORM_AMD__)
    return (v & mask) | top;
#else
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(v), "r"(mask), "r"(top));
    return r;
#endif
}

// (v & mask) ^ sign, as `masked` one instruction.
__device__ __forceinline__ uint32_t masked_xor(uint32_t v, uint32_t mask, uint32_t sign) {
#if defined(__HIP_PLATFORM_AMD__)
    return (v & mask) ^ sign;
#else
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(r) : "r"(v), "r"(mask), "r"(sign));
    return r;
#endif
}

// A pair of weights: codes under bf16's exponent of 128, less the layout's middle, times the pair's scale (r: the pair's number of 16), rounded once.
__device__ __forceinline__ uint32_t scaled(uint32_t codes, uint32_t middle, uint32_t scales, int r) {
    const uint32_t s = __byte_perm(scales, 0, ((r >> 1) & 1) ? 0x3232 : 0x1010);
    const __nv_bfloat162 v = __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&codes), *reinterpret_cast<const __nv_bfloat162*>(&middle)), *reinterpret_cast<const __nv_bfloat162*>(&s));
    return *reinterpret_cast<const uint32_t*>(&v);
}

// Pairs 4 q to 4 q + 3 of a lane's 16 in a step, the bits Fmt::decode gives them: a few at a time, just before their products, so that few registers hold weights.
__device__ __forceinline__ void weights(const glib::Int4&, const glib::Int4::St& st, int q, uint32_t (&R)[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) R[i] = scaled(masked(st.lo[q] >> (4 * i), 0x000F000Fu, 0x43004300u), 0x43084308u, st.sc[q], i);
}
__device__ __forceinline__ void weights(const glib::Int5&, const glib::Int5::St& st, int q, uint32_t (&R)[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) R[i] = scaled(masked(st.lo[q] >> (4 * i), 0x000F000Fu, 0x43004300u) | (((st.hi >> (4 * q + i)) & 0x00010001u) << 4), 0x43104310u, st.sc[q], i);
}
__device__ __forceinline__ void weights(const glib::Int6&, const glib::Int6::St& st, int q, uint32_t (&R)[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = 4 * q + i;
        R[i] = scaled(masked(st.lo[q] >> (4 * i), 0x000F000Fu, 0x43004300u) | (((st.hi[r >> 3] >> (2 * (r & 7))) & 0x00030003u) << 4), 0x43204320u, st.sc[q], i);
    }
}
__device__ __forceinline__ void weights(const glib::Int4H& f, const glib::Int4::St& st, int q, uint32_t (&R)[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t h = (st.sc[q] >> (16 * ((i >> 1) & 1))) & 0xFFFFu, w = st.lo[q] >> (4 * i);
        const float sc = __uint_as_float(((h & 0x8000u) << 16) | ((((h >> 11) & 0xFu) + f.base) << 23) | ((h & 0x7FFu) << 12));
        const float a = __uint_as_float(0x4B000000u | (w & 0xFu)) - 8388616.f, b = __uint_as_float(0x4B000000u | ((w >> 16) & 0xFu)) - 8388616.f;
        const __nv_bfloat162 v = __floats2bfloat162_rn(__fmul_rn(a, sc), __fmul_rn(b, sc));
        R[i] = *reinterpret_cast<const uint32_t*>(&v);
    }
}

__device__ __forceinline__ void weights(const Lossless&, const Lossless::St& st, int q, uint32_t (&R)[4]) {
#pragma unroll
    for (int i = 0; i < 4; i++) R[i] = __byte_perm(st.low[2 * q + (i >> 1)], st.high[2 * q + (i >> 1)], i & 1 ? 0x7362 : 0x5140);
}

// The exact four-bit layout's weights by bf16x2 products alone: a scale of twelve bits is the sum of two bf16s, its first eight bits and its last four, a code (four bits) by the last four is exact, and one rounding of
// the sum of both products is the rounded product of the code and the whole scale. Five instructions a pair beside nine, and the bits of the form above.
__device__ __forceinline__ void weights(const Int4H2& f, const glib::Int4::St& st, int q, uint32_t (&R)[4]) {
    // (a scale's exponent and first seven bits lie together, so one shift and one mask bring both to bf16's places. The last four bits: a bf16 of an exponent four less with them as its last, less the same number without them)
    const uint32_t sc = st.sc[q], hi = (((sc >> 4) & 0x07FF07FFu) + f.base * 0x00800080u) | (sc & 0x80008000u), low = hi - 0x02000200u;
    const uint32_t rest = sk_fma2((low & 0xFFF0FFF0u) | (sc & 0x000F000Fu), 0x3F803F80u, masked_xor(low, 0xFFF0FFF0u, 0x80008000u));
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t half = (i >> 1) & 1 ? 0x3232 : 0x1010, k = sk_fma2(masked(st.lo[q] >> (4 * i), 0x000F000Fu, 0x43004300u), 0x3F803F80u, 0xC308C308u);  // (the code less 8)
        R[i] = sk_fma2(k, __byte_perm(hi, 0, half), sk_fma2(k, __byte_perm(rest, 0, half), 0x80008000u));
    }
}

// A thread's sums begun anew, as the products of dense_hopper.cu begin theirs (`set_aside` there): each cut in two without a loss, itself rounded to bf16, which is set aside in shared memory, and the exact rest, which stays in
// its register. `some`: a part is there, to be joined first; `more`: columns follow, so set aside.
__device__ __forceinline__ void set_aside(float (&acc)[8][4], int4* kept, int way, bool some, bool more) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
        if (some) {
            const int4 h = kept[i * way];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint32_t two = k < 4 ? (k < 2 ? h.x : h.y) : (k < 6 ? h.z : h.w);
                acc[2 * i + (k >> 2)][k & 3] += __uint_as_float(k & 1 ? two & 0xFFFF0000u : two << 16);
            }
        }
        if (more) {
            uint32_t two[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                float &a = acc[2 * i + (k >> 1)][2 * (k & 1)], &b = acc[2 * i + (k >> 1)][2 * (k & 1) + 1];
                const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
                two[k] = *reinterpret_cast<const uint32_t*>(&v);
                // (a sum that is infinite stays so: what is no number gives way to the other of fminf's two)
                a = fminf(a - __uint_as_float(two[k] << 16), 0x1p126f), b = fminf(b - __uint_as_float(two[k] & 0xFFFF0000u), 0x1p126f);
            }
            kept[i * way] = make_int4((int)two[0], (int)two[1], (int)two[2], (int)two[3]);
        }
    }
}

template <class Fmt> constexpr bool LOSSLESS = false;
template <> constexpr bool LOSSLESS<Lossless> = true;
template <class Fmt> __device__ __forceinline__ const unsigned char* scales_of(const Fmt& f) { return f.scales; }
__device__ __forceinline__ const unsigned char* scales_of(const Lossless&) { return nullptr; }
template <class Fmt> __device__ __forceinline__ const uint32_t* exceptions_of(const Fmt&) { return nullptr; }
__device__ __forceinline__ const uint32_t* exceptions_of(const Lossless& f) { return f.exc; }

// The sizes of a tile of MT times 16 rows by RBB row blocks, KW warps along the columns and NB turns of TURN stages in shared memory; in pieces of 16 bytes. ANEW: its sums are begun anew, and each 16 rows' have a place for the part set
// aside (one is where the warps meet, which nobody uses until a tile is done).
template <class Fmt, int MT, int RBB, int KW, int NB, bool ANEW = false, int TURN = 1> struct Tile {
    static constexpr int THREADS = 32 * RBB * KW, TM = 16 * MT;
    static constexpr int XR = 4 * KW, X = TM * XR, XN = (X + THREADS - 1) / THREADS;                                     // a row of x's columns of a stage, all of them, copies a thread
    static constexpr int SB = Step<Fmt>::BYTES / 16, WR = 2 * KW * SB, W = RBB * WR, WN = (W + THREADS - 1) / THREADS;  // a step's codes, a row block's, all of them, copies a thread
    static constexpr int SR = LOSSLESS<Fmt> ? 32 * KW : 8 * KW, S = RBB * SR, STAGE = X + W + S;                         // a row block's scales, or its exceptions, a piece a thread; all of them
    static constexpr int SUMS = 8 * 32 * RBB, PART = MT * SUMS;                                                         // a warp a row block's sums of 16 rows, and of the tile
    static constexpr int SCRATCH = LOSSLESS<Fmt> ? 2 * THREADS : 0;                                                     // (`load_lossless`)
    static constexpr int PLACES = ANEW ? PART : SUMS;
    static constexpr int STAGES = NB * TURN, AHEAD = 1 + (NB - 2) * TURN;                                               // the stages in shared memory, and those of them that are asked for before the first product
    static constexpr int SHARED = 16 * (STAGES * STAGE + PLACES + SCRATCH);
    static_assert(S <= THREADS && KW == 2 && (!LOSSLESS<Fmt> || (TURN == 1 && 16 * 32 == Lossless::EXC)));
};

// A second matrix of a launch (`tile_body`'s TWO): of the same layout and columns, multiplied by the same rows of x. Its row blocks' groups are counted behind the first one's, so that the blocks of the launch share out the
// stages of both as they share out one matrix's, and its products go to a place of their own.
struct Second {
    const unsigned char *data, *scales;
    unsigned base;
    unsigned short* y;
    int N;
};
// (a matrix of the exact four-bit layout has the exponent of its scales for itself)
template <class Fmt> __device__ __forceinline__ void turn_to(Fmt&, unsigned) {}
__device__ __forceinline__ void turn_to(Int4H2& f, unsigned base) { f.base = base; }

template <int WHICH> struct Part { static constexpr int OF = WHICH; };  // (what of a stage is copied, `copies` below: 1 its columns of x, 2 its weights, 3 both)

// K a multiple of 32 KW, N of 64, M at most the tile's rows. parts: two of the tile's sums a block of the grid; done: two counts for each group of RBB row blocks, 0 before and after. wide: y of floats, the sums as they are.
// RUN: the stages after which a tile of 16 rows begins its sums anew (32 inputs of a sum each, one after another), or 0 for sums in one run however long.
// early: the launch may have begun before the one just before it on the stream ended (`earlier_done`, engine.cu). The weights of the first stages are asked for at once; x, y, parts and done are touched only behind the wait. The
// weights are the pack's own bytes, which no kernel of a step writes. That order, the weights, then the wait, then x, is humming's (humming-kernels 0.1.20, https://github.com/vllm-project/humming:
// include/humming/kernel/humming.cuh; Copyright Humming contributors; Apache License 2.0).
// TWO: the products by `second` too, in the same launch.
template <class Fmt, int MT, int RBB, int KW, int NB, int RUN = 0, int TURN = 1, bool TWO = false>
__device__ __forceinline__ void tile_body(Fmt f, const unsigned short* __restrict__ x, unsigned short* __restrict__ y, int N, int K, int M, bool wide, float4* __restrict__ parts, int* __restrict__ done, bool early = false,
                                          const Second& second = Second{}) {
    static_assert(!TWO || !LOSSLESS<Fmt>);
    using C = Tile<Fmt, MT, RBB, KW, NB, (RUN > 0), TURN>;
    extern __shared__ int4 sh[];
    __shared__ int came;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rb = warp % RBB, kw = warp / RBB, RB = N / 64, S = K / (32 * KW);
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
    if (other(g)) turn_to(f, second.base);

    // The copies: this thread's pieces of a stage, from places stepped on by a stage at a time (a group's stages are its row blocks' whole rows, so that the next group's begin RBB - 1 row blocks on).
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(sh);
    const int xr = tid / C::XR, xc = tid % C::XR, x_way = K / 8, w_way = K / 16 * C::SB, s_way = K / 32 * 8;
    const uint32_t x_to = base + 16 * (xr * C::XR + (xc ^ (xr & 7 & (C::XR - 1)))), w_to = base + 16 * (C::X + tid), s_to = base + 16 * (C::X + C::W + tid);
    const int4 *const x4 = (const int4*)x, *const w4 = (const int4*)f.data, *const s4 = (const int4*)scales_of(f);
    int fu = u0, fs = s, fg = g, x_at = xr * x_way + xc + s * C::XR, w_at = first_of(g) * w_way + s * C::WR, s_at = (first_of(g) + tid / C::SR) * s_way + s * C::SR + tid % C::SR, x_d[C::XN], w_d[C::WN];
    bool x_has[C::XN], w_has[C::WN], s_has;
#pragma unroll
    for (int i = 0; i < C::XN; i++) x_d[i] = i * (C::THREADS / C::XR) * x_way, x_has[i] = xr + i * (C::THREADS / C::XR) < (M < C::TM ? M : C::TM);
#pragma unroll
    for (int i = 0; i < C::WN; i++) w_d[i] = (tid + C::THREADS * i) / C::WR * w_way + (tid + C::THREADS * i) % C::WR;
    const auto group = [&]() {
#pragma unroll
        for (int i = 0; i < C::WN; i++) w_has[i] = tid + C::THREADS * i < C::W && first_of(fg) + (tid + C::THREADS * i) / C::WR < blocks_of(fg);
        s_has = !LOSSLESS<Fmt> && tid < C::S && first_of(fg) + tid / C::SR < blocks_of(fg);
    };
    group();
    // The lossless layout: where the runs of exceptions of this warp's two steps begin and end, for the stages in shared memory, the one that is read first (`runs`), and for the next one to be fetched (`soon`): asked for a stage
    // ahead, since how much is copied goes by them. The stages past the block's last one and the row blocks past the matrix have none.
    constexpr bool LL = LOSSLESS<Fmt>;
    [[maybe_unused]] int runs[NB][3], soon[3];
    const auto ask = [&]() {
        if constexpr (LL) {
            soon[0] = soon[1] = soon[2] = 0;
            if (fu < u1 && fg * RBB + rb < RB) {
                const int32_t* const e = f.exc_base + ((int64_t)(fg * RBB + rb) * (K / 16) + 4 * fs + 2 * kw);
#pragma unroll
                for (int i = 0; i < 3; i++) soon[i] = __ldg(e + i);
            }
        }
    };
    // The copies of the next stage to its place `to`: its columns of x (ROWS), its weights and their scales (WEIGHTS), or both.
    const auto copies = [&](uint32_t to, int stage, auto part) {
        constexpr bool ROWS = decltype(part)::OF & 1, WEIGHTS = decltype(part)::OF & 2;
        if constexpr (LL && WEIGHTS) {
#pragma unroll
            for (int i = 0; i < 3; i++) runs[stage][i] = soon[i];
            int at, some;
            glib::exc_copy(soon[0], soon[2], Lossless::EXC, at, some);
            // (by a function every layout has: the compiler reads this line for the others too, since the condition above waits for what `part` is)
            if (4 * lane < some) glib::cp_async16(s_to + to, exceptions_of(f) + at + 4 * lane, 16);
        }
        if (fu < u1) {
            if constexpr (ROWS) {
#pragma unroll
                for (int i = 0; i < C::XN; i++)
                    if (x_has[i]) glib::cp_async16(x_to + to + 16 * i * C::THREADS, x4 + (x_at + x_d[i]), 16);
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
        }
        if constexpr (WEIGHTS) ask();
    };
    const auto fetch = [&](uint32_t to, int stage) { copies(to, stage, Part<3>()); };
    const auto wait = [&]() {
        glib::cp_wait<NB - 2>();
        __syncthreads();
    };

    uint32_t a[2][MT][4];
    typename Fmt::St st[2];
    float acc[MT][8][4];
    const auto zero = [&]() {
#pragma unroll
        for (int i = 0; i < MT * 32; i++) ((float*)acc)[i] = 0.f;
    };
    const int r8 = lane & 7 & (C::XR - 1), c0 = 4 * kw + (lane >> 4);
    const uint32_t x_rd = base + 16 * ((lane & 15) * C::XR + (c0 ^ r8)), x_rd1 = base + 16 * ((lane & 15) * C::XR + ((c0 + 2) ^ r8));
    const uint8_t *const w_rd = (uint8_t*)sh + 16 * (C::X + rb * C::WR + 2 * kw * C::SB), *const s_rd = (uint8_t*)sh + 16 * (C::X + C::W + rb * C::SR + 8 * kw + (lane >> 2));
    [[maybe_unused]] uint32_t* const scratch = (uint32_t*)(sh + C::STAGES * C::STAGE + C::PLACES) + 256 * warp;
    if constexpr (LL) {
        ((uint4*)scratch)[2 * lane] = ((uint4*)scratch)[2 * lane + 1] = make_uint4(0u, 0u, 0u, 0u);
        __syncwarp();  // (before a lane hands another one an exception)
    }
    const auto load = [&](int k, uint32_t at, int stage) {
#pragma unroll
        for (int j = 0; j < MT; j++) glib::ldmatrix_x4(a[k][j], (k ? x_rd1 : x_rd) + at + 16 * 16 * C::XR * j);
        if constexpr (LL) {
            int first, some;
            glib::exc_copy(runs[stage][0], runs[stage][2], Lossless::EXC, first, some);
            load_lossless(st[k], f, w_rd + at + 16 * C::SB * k, runs[stage][k], runs[stage][k + 1], (const uint32_t*)((const uint8_t*)sh + 16 * (C::X + C::W + 32 * warp) + at), some < 0 ? -1 : first, lane, scratch);
        } else {
            load_codes(st[k], w_rd + at + 16 * C::SB * k, lane);
            if (k == 0) {
                const int4 c = *(const int4*)(s_rd + at);
                st[0].sc[0] = c.x, st[0].sc[1] = c.y, st[0].sc[2] = c.z, st[0].sc[3] = c.w;
            } else {
                st[1].sc[0] = st[0].sc[0], st[1].sc[1] = st[0].sc[1], st[1].sc[2] = st[0].sc[2], st[1].sc[3] = st[0].sc[3];
            }
        }
    };
    const auto products = [&](int k) {
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t R[4];
            weights(f, st[k], q, R);
#pragma unroll
            for (int j = 0; j < MT; j++) {
                glib::mma16816(acc[j][2 * q], a[k][j], R[0], R[1]);
                glib::mma16816(acc[j][2 * q + 1], a[k][j], R[2], R[3]);
            }
        }
    };
    const int own = rb * 32 + lane;  // a lane's place among the sums of a warp a row block
    float4* const met = (float4*)(sh + C::STAGES * C::STAGE);
    const auto after = [](uint32_t at) { return at == 16 * C::STAGE * (C::STAGES - 1) ? 0 : at + 16 * C::STAGE; };

    zero();
    ask();
    if (early) {
        const int x_0 = x_at, w_0 = w_at, s_0 = s_at;
#pragma unroll
        for (int i = 0; i < C::AHEAD; i++) copies(16 * C::STAGE * i, i, Part<2>());
        glib::cp_commit();
        earlier_done();
        next_may_begin();
        // (back to the block's first stage, for the same stages' columns of x)
        fu = u0, fs = s, fg = g, x_at = x_0, w_at = w_0, s_at = s_0;
        group();
#pragma unroll
        for (int i = 0; i < C::AHEAD; i++) {
            copies(16 * C::STAGE * i, i, Part<1>());
            if (i % TURN == 0) glib::cp_commit();  // (as below; the weights' copies were asked for before these, so that a wait for these is one for those too)
        }
    } else {
#pragma unroll
        for (int i = 0; i < C::AHEAD; i++) {
            fetch(16 * C::STAGE * i, i);
            if (i % TURN == 0) glib::cp_commit();  // (the first turn is one stage, whatever a turn is: the first products wait for no more)
        }
    }
    wait();
    load(0, 0, 0);
    uint32_t p = 0, before = 16 * C::STAGE * C::AHEAD;  // the stage that is read, and the first one that is free for the copies: their places
    [[maybe_unused]] int from = u0;       // (the stage the sums were begun at, and whether a part of them is set aside: the first 16 rows' in the places of `met` that this thread writes its half to when the tile is done, the others' behind them)
    [[maybe_unused]] bool kept = false;
    [[maybe_unused]] int4* const aside = (int4*)met + (kw ? 0 : 4) * 32 * RBB + own;
    for (int u = u0; u < u1;) {
        const uint32_t next = after(p);
        load(1, p, 0);
        if constexpr (TURN == 1) {
            fetch(before, NB - 1);
            glib::cp_commit();
            wait();
        } else if ((u - u0) % TURN == 0) {
            // (this warp has all of the turn that ends here in its registers. The places that are filled are the turn's before it, which every warp had read when it came to the wait before this one)
#pragma unroll
            for (int i = 0; i < TURN; i++) fetch(before, 0), before = after(before);
            glib::cp_commit();
            wait();
        }
        products(0);
        load(0, next, 1);
        products(1);
        if constexpr (TURN == 1) before = p;
        p = next, u++;
        if constexpr (LL)
#pragma unroll
            for (int i = 0; i < 3 * (NB - 1); i++) runs[i / 3][i % 3] = runs[i / 3 + 1][i % 3];
        if (++s < S && u < u1) {
            if constexpr (RUN > 0)
                if ((u - from) % RUN == 0) {
#pragma unroll
                    for (int j = 0; j < MT; j++) set_aside(acc[j], aside + j * C::SUMS, 32 * RBB, kept, true);
                    kept = true;
                }
            continue;
        }
        if constexpr (RUN > 0) {
            if (kept)
#pragma unroll
                for (int j = 0; j < MT; j++) set_aside(acc[j], aside + j * C::SUMS, 32 * RBB, true, false);
            from = u, kept = false;
        }

        // This block's part of the tile is done. The two warps along the columns meet in shared memory, 16 rows at a time, and each adds up half of a row block's outputs, always in the same order.
        float half[MT][4][4];
#pragma unroll
        for (int j = 0; j < MT; j++) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; i++) met[(kw ? i : i + 4) * 32 * RBB + own] = make_float4(kw ? acc[j][i][0] : acc[j][i + 4][0], kw ? acc[j][i][1] : acc[j][i + 4][1], kw ? acc[j][i][2] : acc[j][i + 4][2], kw ? acc[j][i][3] : acc[j][i + 4][3]);
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float4 o = met[(kw ? i + 4 : i) * 32 * RBB + own];  // (chosen value by value: a place in acc that is not known when this is compiled would put acc in memory)
                half[j][i][0] = (kw ? acc[j][i + 4][0] : acc[j][i][0]) + o.x, half[j][i][1] = (kw ? acc[j][i + 4][1] : acc[j][i][1]) + o.y;
                half[j][i][2] = (kw ? acc[j][i + 4][2] : acc[j][i][2]) + o.z, half[j][i][3] = (kw ? acc[j][i + 4][3] : acc[j][i][3]) + o.w;
            }
        }
        // Four of a lane's sums of 16 rows and one row block to y: tile j, row block r of the group, the first (h 0) or the last 32 of its outputs.
        const auto put = [&](int j, int r, int h, const float (*v)[4]) {
            if (first_of(g) + r >= blocks_of(g)) return;
            const int o0 = (first_of(g) + r) * 64 + 32 * h + (lane & 3) * 2, n = other(g) ? second.N : N;
            unsigned short* const to = other(g) ? second.y : y;
#pragma unroll
            for (int two = 0; two < 2; two++) {
                const int m = j * 16 + (lane >> 2) + two * 8;
                if (m >= M) continue;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const size_t at = (size_t)m * n + o0 + i * 8;
                    if (wide) *(float2*)((float*)to + at) = make_float2(v[i][2 * two], v[i][2 * two + 1]);
                    else *(__nv_bfloat162*)(to + at) = __floats2bfloat162_rn(v[i][2 * two], v[i][2 * two + 1]);
                }
            }
        };
        const int top = g * S;
        if (top >= u0 && s == S) {
#pragma unroll
            for (int j = 0; j < MT; j++) put(j, rb, kw, half[j]);
        } else {
            // One of several blocks': each puts its part in a place of its own (the first of its two where the part begins with the block), but for the last to come. That one keeps its part, waits until the others',
            // who are all at it by then and wait for nobody, are written, and adds them all up in the blocks' order. (The parts are the most of what such a product costs beside its weights: one less of them to
            // write and to read, and none of the rows there are not.)
            const uint32_t first = ((uint32_t)(top + 1) * nb - 1) / all, fin = ((uint32_t)(top + S) * nb - 1) / all;
            const auto place = [&](uint32_t b) { return parts + (size_t)(2 * b + (cut(b) < top)) * C::PART + own + 4 * kw * 32 * RBB; };
            int *const count = done + 2 * g, *const written = count + 1;
            const int others = (int)(fin - first);
            if (tid == 0) came = atomicAdd(count, 1);
            __syncthreads();
            if (came < others) {
                float4* const at = place(me);
#pragma unroll
                for (int j = 0; j < MT; j++)
                    if (j * 16 + (lane >> 2) < M)
#pragma unroll
                        for (int i = 0; i < 4; i++) at[(j * 8 + i) * 32 * RBB] = make_float4(half[j][i][0], half[j][i][1], half[j][i][2], half[j][i][3]);
                __threadfence();
                __syncthreads();
                if (tid == 0) atomicAdd(written, 1);
            } else {
                if (tid == 0) {
                    while (*(volatile int*)written != others) {}
                    count[0] = 0, count[1] = 0;  // ready for the next product
                }
                __syncthreads();
                __threadfence();
#pragma unroll
                for (int j = 0; j < MT; j++) {
                    if (j * 16 + (lane >> 2) >= M) continue;
                    float v[4][4];
#pragma unroll
                    for (int i = 0; i < 16; i++) ((float*)v)[i] = 0.f;
                    for (uint32_t b = first; b <= fin; b += AT_ONCE) {
                        float4 o[AT_ONCE][4];
#pragma unroll
                        for (uint32_t q = 0; q < AT_ONCE; q++) {
                            const float4* at = place(b + q) + j * 8 * 32 * RBB;
                            const bool there = b + q <= fin && b + q != me;
#pragma unroll
                            for (int i = 0; i < 4; i++) o[q][i] = there ? __ldcg(at + i * 32 * RBB) : make_float4(0.f, 0.f, 0.f, 0.f);
                        }
#pragma unroll
                        for (uint32_t q = 0; q < AT_ONCE; q++) {
                            const bool mine = b + q == me;
#pragma unroll
                            for (int i = 0; i < 4; i++) {
                                v[i][0] += mine ? half[j][i][0] : o[q][i].x, v[i][1] += mine ? half[j][i][1] : o[q][i].y;
                                v[i][2] += mine ? half[j][i][2] : o[q][i].z, v[i][3] += mine ? half[j][i][3] : o[q][i].w;
                            }
                        }
                    }
                    put(j, rb, kw, v);
                }
            }
        }
        zero();
        if (s == S) {
            s = 0, g++;
            if (TWO && g == G1) turn_to(f, second.base);
        }
    }
}

__device__ __forceinline__ glib::Int4 of(const glib::Int4*, const unsigned char* data, const unsigned char* scales, unsigned) { return glib::Int4{data, scales}; }
__device__ __forceinline__ glib::Int5 of(const glib::Int5*, const unsigned char* data, const unsigned char* scales, unsigned) { return glib::Int5{data, scales}; }
__device__ __forceinline__ glib::Int6 of(const glib::Int6*, const unsigned char* data, const unsigned char* scales, unsigned) { return glib::Int6{data, scales}; }
__device__ __forceinline__ glib::Int4H of(const glib::Int4H*, const unsigned char* data, const unsigned char* scales, unsigned base) {
    glib::Int4H f;
    f.data = data, f.scales = scales, f.base = base;
    return f;
}

}  // namespace rowtile

// Tiles of 16, 32, 48 and 64 rows by 128 outputs, two warps along the 64 columns of a stage, four stages. src/skinny.rs has their shared memory's bytes (`tile_shared`), which these assertions hold it to.
#define ROW_TILE(NAME, FMT, MT, SHARED_) \
    extern "C" __global__ void __launch_bounds__(128, 1) rowtile##NAME(const unsigned char* data, const unsigned char* scales, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide, float* parts, int* done) { \
        static_assert(rowtile::Tile<glib::FMT, MT, 2, 2, 4>::SHARED == SHARED_, "tile_shared"); \
        rowtile::tile_body<glib::FMT, MT, 2, 2, 4>(rowtile::of((const glib::FMT*)nullptr, data, scales, base), x, y, N, K, M, wide != 0, (float4*)parts, done); \
    }
ROW_TILE(1l4, Int4, 1, 34816)
ROW_TILE(2l4, Int4, 2, 43008)
ROW_TILE(3l4, Int4, 3, 51200)
ROW_TILE(4l4, Int4, 4, 59392)
ROW_TILE(1l5, Int5, 1, 38912)
ROW_TILE(2l5, Int5, 2, 47104)
ROW_TILE(3l5, Int5, 3, 55296)
ROW_TILE(4l5, Int5, 4, 63488)
ROW_TILE(1l6, Int6, 1, 43008)
ROW_TILE(2l6, Int6, 2, 51200)
ROW_TILE(3l6, Int6, 3, 59392)
ROW_TILE(4l6, Int6, 4, 67584)
ROW_TILE(1l4h, Int4H, 1, 34816)
ROW_TILE(2l4h, Int4H, 2, 43008)
ROW_TILE(3l4h, Int4H, 3, 51200)
ROW_TILE(4l4h, Int4H, 4, 59392)
#undef ROW_TILE
// The same tiles with their sums begun anew every 16 stages, 512 inputs of a warp's, for Hopper: a block's run of stages there can be 64 long, and the sums of 2,048 inputs in a row lean by more than those of the library's product, which
// adds a row up in more parts. Each 16 rows past the first take 8 KB more of shared memory (src/skinny.rs `tile_shared`).
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define ANEW_BODY(FMT, MT, SHARED_) \
    static_assert(rowtile::Tile<glib::FMT, MT, 2, 2, 4, true>::SHARED == SHARED_, "tile_shared"); \
    rowtile::tile_body<glib::FMT, MT, 2, 2, 4, 16>(rowtile::of((const glib::FMT*)nullptr, data, scales, base), x, y, N, K, M, wide != 0, (float4*)parts, done);
#else
#define ANEW_BODY(FMT, MT, SHARED_)
#endif
#define ANEW_TILE(NAME, FMT, MT, SHARED_) \
    extern "C" __global__ void __launch_bounds__(128, 1) NAME(const unsigned char* data, const unsigned char* scales, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide, float* parts, int* done) { \
        waits_first(); \
        ANEW_BODY(FMT, MT, SHARED_) \
    }
ANEW_TILE(rowtile1al4, Int4, 1, 34816)
ANEW_TILE(rowtile2al4, Int4, 2, 51200)
ANEW_TILE(rowtile3al4, Int4, 3, 67584)
ANEW_TILE(rowtile4al4, Int4, 4, 83968)
ANEW_TILE(rowtile1al5, Int5, 1, 38912)
ANEW_TILE(rowtile2al5, Int5, 2, 55296)
ANEW_TILE(rowtile3al5, Int5, 3, 71680)
ANEW_TILE(rowtile4al5, Int5, 4, 88064)
ANEW_TILE(rowtile1al6, Int6, 1, 43008)
ANEW_TILE(rowtile2al6, Int6, 2, 59392)
ANEW_TILE(rowtile3al6, Int6, 3, 75776)
ANEW_TILE(rowtile4al6, Int6, 4, 92160)
ANEW_TILE(rowtile1al4h, Int4H, 1, 34816)
ANEW_TILE(rowtile2al4h, Int4H, 2, 51200)
ANEW_TILE(rowtile3al4h, Int4H, 3, 67584)
ANEW_TILE(rowtile4al4h, Int4H, 4, 83968)
#undef ANEW_TILE
#undef ANEW_BODY
// The lossless layout's, on Hopper alone.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LOSSLESS_BODY(MT, RBB, RUN, SHARED_) \
    static_assert(rowtile::Tile<rowtile::Lossless, MT, RBB, 2, 4>::SHARED == SHARED_, "lossless_shared"); \
    rowtile::tile_body<rowtile::Lossless, MT, RBB, 2, 4, RUN>(rowtile::Lossless{data, exc, exc_base, hb4}, x, y, N, K, M, wide != 0, (float4*)parts, done);
#else
#define LOSSLESS_BODY(MT, RBB, RUN, SHARED_)
#endif
#define LOSSLESS_TILE(NAME, THREADS, MT, RBB, RUN, SHARED_) \
    extern "C" __global__ void __launch_bounds__(THREADS, 1) NAME(const unsigned char* data, const unsigned int* exc, const int* exc_base, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned hb4, int wide, float* parts, int* done) { \
        waits_first(); \
        LOSSLESS_BODY(MT, RBB, RUN, SHARED_) \
    }
LOSSLESS_TILE(rowtile2l12, 128, 2, 2, 0, 86016)
LOSSLESS_TILE(rowtile3l12, 128, 3, 2, 0, 94208)
LOSSLESS_TILE(rowtile4l12, 128, 4, 2, 0, 102400)
LOSSLESS_TILE(rowtile1wl12, 256, 1, 4, 64, 147456)
#undef LOSSLESS_TILE
#undef LOSSLESS_BODY
// 16 rows by 256 outputs, for the products of 1 to 16 rows on Hopper. Measured there on an H100 PCIe beside the 128 outputs above and at up to ten stages: a processor of that class needs more bytes on their way, and more warps to
// unpack them, than a tile half as wide has. Their sums are begun anew every 64 stages, 2,048 inputs of a warp's.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
namespace rowtile {
using glib::Int4;
using glib::Int5;
using glib::Int6;
__device__ __forceinline__ Int4H2 of(const Int4H2*, const unsigned char* data, const unsigned char* scales, unsigned base) {
    Int4H2 f;
    f.data = data, f.scales = scales, f.base = base;
    return f;
}
}  // namespace rowtile
#define FIRST_BODY(FMT, SHARED_) \
    static_assert(rowtile::Tile<rowtile::FMT, 1, 4, 2, 4>::SHARED == SHARED_, "first_shared"); \
    rowtile::tile_body<rowtile::FMT, 1, 4, 2, 4, 64>(rowtile::of((const rowtile::FMT*)nullptr, data, scales, base), x, y, N, K, M, wide != 0, (float4*)parts, done, early != 0);
#else
#define FIRST_BODY(FMT, SHARED_)
#endif
#define FIRST_ROWS(NAME, FMT, SHARED_) \
    extern "C" __global__ void __launch_bounds__(256, 1) NAME(const unsigned char* data, const unsigned char* scales, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide, float* parts, int* done, int early) { \
        FIRST_BODY(FMT, SHARED_) \
    }
FIRST_ROWS(rowtile1wl4, Int4, 61440)
FIRST_ROWS(rowtile1wl5, Int5, 69632)
FIRST_ROWS(rowtile1wl6, Int6, 77824)
FIRST_ROWS(rowtile1wl4h, Int4H2, 61440)
#undef FIRST_ROWS
#undef FIRST_BODY
// The same tile over two matrices that multiply the same rows (`Second`): an attention's queries, keys and values and its indexer's queries and keys, where the second product alone is too small for the processors and still costs a
// launch. One product of both is vLLM's way with them (vllm/models/qwen4_exp/nvidia/qsa.py, which joins the two matrices when it loads them; Copyright contributors to the vLLM project; Apache License 2.0). Here each matrix stays the pack's own, and a launch reads both.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define PAIR_BODY(FMT) \
    rowtile::tile_body<rowtile::FMT, 1, 4, 2, 4, 64, 1, true>(rowtile::of((const rowtile::FMT*)nullptr, data, scales, base), x, y, N, K, M, false, (float4*)parts, done, early != 0, rowtile::Second{data2, scales2, base2, y2, N2});
#else
#define PAIR_BODY(FMT)
#endif
#define PAIR_ROWS(NAME, FMT) \
    extern "C" __global__ void __launch_bounds__(256, 1) NAME(const unsigned char* data, const unsigned char* scales, const unsigned char* data2, const unsigned char* scales2, const unsigned short* x, unsigned short* y, unsigned short* y2, int N, \
                                                              int N2, int K, int M, unsigned base, unsigned base2, float* parts, int* done, int early) { \
        PAIR_BODY(FMT) \
    }
PAIR_ROWS(pairrows1l4, Int4)
PAIR_ROWS(pairrows1l5, Int5)
PAIR_ROWS(pairrows1l6, Int6)
PAIR_ROWS(pairrows1l4h, Int4H2)
#undef PAIR_ROWS
#undef PAIR_BODY
// The same by 384 outputs, twelve warps, for the matrices whose blocks have many stages (src/skinny.rs `wide_shape`): there a launch lasts as long as a processor takes to unpack its weights, not as long as the memory takes to bring
// them, and eight warps leave it waiting between their instructions. Twelve are as many as the registers of the tile above allow. The number follows humming (humming-kernels 0.1.20, https://github.com/vllm-project/humming:
// src/humming/tune/sm90_policies.py; Copyright Humming contributors; Apache License 2.0), which runs up to sixteen a processor for such products, as two blocks. In turns of one stage (firstrows1) and of two (firstrows2): the same bits.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WIDE_BODY(FMT, TURN, SHARED_) \
    static_assert(rowtile::Tile<rowtile::FMT, 1, 6, 2, 4, true, TURN>::SHARED == SHARED_, "first_shared"); \
    rowtile::tile_body<rowtile::FMT, 1, 6, 2, 4, 64, TURN>(rowtile::of((const rowtile::FMT*)nullptr, data, scales, base), x, y, N, K, M, wide != 0, (float4*)parts, done, early != 0);
#else
#define WIDE_BODY(FMT, TURN, SHARED_)
#endif
#define FIRST_WIDE(NAME, FMT, TURN, SHARED_) \
    extern "C" __global__ void __launch_bounds__(384, 1) NAME(const unsigned char* data, const unsigned char* scales, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide, float* parts, int* done, int early) { \
        WIDE_BODY(FMT, TURN, SHARED_) \
    }
FIRST_WIDE(firstrows1l4, Int4, 1, 88064)
FIRST_WIDE(firstrows1l5, Int5, 1, 100352)
FIRST_WIDE(firstrows1l6, Int6, 1, 112640)
FIRST_WIDE(firstrows1l4h, Int4H2, 1, 88064)
FIRST_WIDE(firstrows2l4, Int4, 2, 151552)
FIRST_WIDE(firstrows2l5, Int5, 2, 176128)
FIRST_WIDE(firstrows2l6, Int6, 2, 200704)
FIRST_WIDE(firstrows2l4h, Int4H2, 2, 151552)
#undef FIRST_WIDE
#undef WIDE_BODY
