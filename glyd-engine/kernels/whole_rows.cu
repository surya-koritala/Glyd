// Products of 1 to 16 rows on Hopper by a matrix of the four-, five- and six-bit block layouts (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T, a block 8 to 64 outputs and all their columns.
//
// Written after vLLM's CuteSkinnyGemm (vllm/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py of https://github.com/vllm-project/vllm; Apache License 2.0; Copyright contributors to the vLLM project). Taken from it: a block has a
// few outputs and every column, so that no block waits to add its part to another's; its threads stand side by side along the columns and step on over each other; everything goes from memory to registers, with no copies to shared
// memory and one wait of the block, where the threads' sums meet; and the first weights are asked for before the launch waits for the one before it.
// Changed here: the products are the tensor cores' where it has a multiply and an add for each value; a block has half of the 16 outputs that a word of our packs' codes holds, or one, two or four such words' of them; a warp's sums are begun anew every 512 inputs, since
// the tensor cores cut a sum toward zero; and the weights are read in one of two ways, by the same steps and with the same bits: the pack's codes, unpacked by the warp that multiplies them (`Codes`), or a copy of the matrix unpacked
// once into bf16 (`Copied`), as vLLM's are.

namespace wholerows {

constexpr int RUN = 16;  // the pairs of steps after which a warp's sums are begun anew: 512 inputs

// Places 4 q + 2 h and on of a lane's 16 in a step, read as the first ones of a step of these words.
__device__ __forceinline__ void as_first(glib::Int4::St& st, uint32_t lo, uint32_t, uint32_t sc, int, int h) { st.lo[0] = lo >> (8 * h), st.sc[0] = sc >> (16 * h); }
__device__ __forceinline__ void as_first(glib::Int5::St& st, uint32_t lo, uint32_t hi, uint32_t sc, int q, int h) { st.lo[0] = lo >> (8 * h), st.sc[0] = sc >> (16 * h), st.hi = hi >> (4 * q + 2 * h); }
__device__ __forceinline__ void as_first(glib::Int6::St& st, uint32_t lo, uint32_t hi, uint32_t sc, int q, int h) { st.lo[0] = lo >> (8 * h), st.sc[0] = sc >> (16 * h), st.hi[0] = hi >> (8 * (q & 1) + 4 * h); }

// A pair of steps is 32 columns. `ask` starts a lane's loads of one for the block's outputs, `give` has its weights of step k of the two for the sixteen outputs `s` of the block (or for its eight): two words for each eight.
// AHEAD: the pairs that a warp has on their way or in its registers, as many as those hold; no bit turns on it.
template <class Fmt, int EIGHTS> struct Codes {
    // A step's codes begin with what is past their low four bits: 128 bytes of the fifth bits, or 256 of the fifth and the sixth. Then the low bits, eight bytes a lane twice: the outputs' first two sixteens and the last two.
    static constexpr int BYTES = rowtile::Step<Fmt>::BYTES, HIGH = BYTES - 512, SIXTEENS = EIGHTS < 2 ? 1 : EIGHTS / 2, HIGHS = HIGH == 256 && SIXTEENS == 4 ? 2 : 1;
    static constexpr int AHEAD = EIGHTS == 8 ? 2 : EIGHTS == 2 && HIGH > 0 ? 3 : 4;
    struct Words {
        uint32_t lo[2][SIXTEENS], hi[2][HIGHS], sc[SIXTEENS];
    };
    const Fmt f;
    const uint8_t *codes, *scales;
    int lane, q, h;
    __device__ __forceinline__ Codes(const Fmt f, int first, int K, int lane)
        : f(f), codes(f.data + (size_t)(first >> 6) * (K / 16) * BYTES), scales(f.scales + (size_t)(first >> 6) * (K / 32) * 128), lane(lane), q((first >> 4) & 3), h(EIGHTS == 1 ? (first >> 3) & 1 : 0) {}
    __device__ __forceinline__ void ask(Words& w, int pair) const {
        const uint8_t* const two = codes + (size_t)pair * 2 * BYTES;
        const uint32_t* const sc = (const uint32_t*)(scales + (size_t)pair * 128) + 4 * (lane >> 2) + q;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const uint8_t* const p = two + k * BYTES;
            if constexpr (SIXTEENS == 1) w.lo[k][0] = __ldg((const uint32_t*)(p + HIGH + 256 * (q >> 1)) + 2 * lane + (q & 1));
            else {
#pragma unroll
                for (int s = 0; s < SIXTEENS; s += 2) {
                    const uint2 v = __ldg((const uint2*)(p + HIGH + 256 * ((q + s) >> 1)) + lane);
                    w.lo[k][s] = v.x, w.lo[k][s + 1] = v.y;
                }
            }
#pragma unroll
            for (int s = 0; s < HIGHS; s++) {
                w.hi[k][s] = 0;
                if constexpr (HIGH == 128) w.hi[k][s] = __ldg((const uint32_t*)p + lane);
                if constexpr (HIGH == 256) w.hi[k][s] = __ldg((const uint32_t*)p + lane + 32 * ((q >> 1) + s));
            }
        }
        if constexpr (SIXTEENS == 1) w.sc[0] = __ldg(sc);
        if constexpr (SIXTEENS == 2) {
            const uint2 v = __ldg((const uint2*)sc);
            w.sc[0] = v.x, w.sc[1] = v.y;
        }
        if constexpr (SIXTEENS == 4) {
            const uint4 v = __ldg((const uint4*)sc);
            w.sc[0] = v.x, w.sc[1] = v.y, w.sc[2] = v.z, w.sc[3] = v.w;
        }
    }
    __device__ __forceinline__ void give(const Words& w, int k, int s, uint32_t (&R)[4]) const {
        typename Fmt::St st;
        as_first(st, w.lo[k][s], w.hi[k][HIGHS == 2 ? s >> 1 : 0], w.sc[s], q + s, h);
        rowtile::weights(f, st, 0, R);
    }
};

// The copy (`unpack` below writes it): for each eight outputs a run of the matrix's steps, each 32 lanes of the two words that the tensor cores take, 2 N K bytes in all.
template <int EIGHTS> struct Copied {
    static constexpr int AHEAD = EIGHTS == 1 ? 4 : EIGHTS == 2 ? 3 : 2;
    struct Words {
        uint2 r[2][EIGHTS];
    };
    const uint2* at;
    size_t run;
    __device__ __forceinline__ Copied(const unsigned char* copy, int first, int K, int lane) : at((const uint2*)copy + (size_t)(first >> 3) * (K / 16) * 32 + lane), run((size_t)(K / 16) * 32) {}
    __device__ __forceinline__ void ask(Words& w, int pair) const {
#pragma unroll
        for (int k = 0; k < 2; k++)
#pragma unroll
            for (int e = 0; e < EIGHTS; e++) w.r[k][e] = __ldg(at + e * run + (size_t)(2 * pair + k) * 32);
    }
    __device__ __forceinline__ void give(const Words& w, int k, int s, uint32_t (&R)[4]) const {
#pragma unroll
        for (int e = 0; e < (EIGHTS < 2 ? 1 : 2); e++) R[2 * e] = w.r[k][2 * s + e].x, R[2 * e + 1] = w.r[k][2 * s + e].y;
    }
};

// N a multiple of 64, K of 32, M at most 16; blocks of 2 to 16 warps. EIGHTS: the eights of outputs a block has, 1, 2, 4 or 8. wide: y of floats, the sums as they are.
// How many warps share the columns decides where a sum is cut, and is a matter of the matrix and the GPU alone (src/skinny/whole.rs `cut`): a row has the same bits at any number of rows. How many outputs a block has moves none of them.
// early: the launch may have begun before the one just before it on the stream ended (`earlier_done`, engine.cu). The weights of the first pairs are asked for at once: they are the model's own bytes, which no kernel of a step
// writes. x and y are touched only behind the wait.
template <class Read, int EIGHTS>
__device__ __forceinline__ void body(const Read read, const unsigned short* __restrict__ x, unsigned short* __restrict__ y, int first, int N, int K, int M, bool wide, bool early) {
    extern __shared__ float4 met[];  // [warps][EIGHTS][32]
    constexpr int A = Read::AHEAD, SIXTEENS = EIGHTS < 2 ? 1 : EIGHTS / 2, HALVES = EIGHTS < 2 ? 1 : 2;
    struct Pair {
        typename Read::Words w;
        uint32_t a[2][4];
    };
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, W = blockDim.x >> 5, pairs = K / 32, mine = warp < pairs ? (pairs - warp + W - 1) / W : 0;
    const int r0 = lane >> 2, r1 = r0 + 8;
    const bool has0 = r0 < M, has1 = r1 < M;
    const unsigned short *const x0 = x + (size_t)r0 * K + warp * 32 + 2 * (lane & 3), *const x1 = x0 + (size_t)8 * K;
    const auto rows_of = [&](Pair& p, int t) {
        const unsigned short *const p0 = x0 + t * W * 32, *const p1 = x1 + t * W * 32;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            p.a[k][0] = has0 ? *(const uint32_t*)(p0 + 16 * k) : 0u, p.a[k][2] = has0 ? *(const uint32_t*)(p0 + 16 * k + 8) : 0u;
            p.a[k][1] = has1 ? *(const uint32_t*)(p1 + 16 * k) : 0u, p.a[k][3] = has1 ? *(const uint32_t*)(p1 + 16 * k + 8) : 0u;
        }
    };

    Pair ahead[A];
#pragma unroll
    for (int i = 0; i < A; i++)
        if (i < mine) read.ask(ahead[i].w, i * W + warp);
    if (early) {
        earlier_done();
        next_may_begin();
    }
#pragma unroll
    for (int i = 0; i < A; i++)
        if (i < mine) rows_of(ahead[i], i);
    float acc[EIGHTS][4], sum[EIGHTS][4];
#pragma unroll
    for (int e = 0; e < EIGHTS; e++)
#pragma unroll
        for (int i = 0; i < 4; i++) acc[e][i] = sum[e][i] = 0.f;
    const auto joined = [&]() {  // (rounded to the nearest)
#pragma unroll
        for (int e = 0; e < EIGHTS; e++)
#pragma unroll
            for (int i = 0; i < 4; i++) sum[e][i] += acc[e][i], acc[e][i] = 0.f;
    };
    for (int t = 0; t < mine; t += A) {
#pragma unroll
        for (int i = 0; i < A; i++) {
            if (t + i >= mine) break;
            const Pair now = ahead[i];
            if (t + i + A < mine) read.ask(ahead[i].w, (t + i + A) * W + warp), rows_of(ahead[i], t + i + A);
#pragma unroll
            for (int k = 0; k < 2; k++)
#pragma unroll
                for (int s = 0; s < SIXTEENS; s++) {
                    uint32_t R[4];
                    read.give(now.w, k, s, R);
#pragma unroll
                    for (int e = 0; e < HALVES; e++) glib::mma16816(acc[2 * s + e], now.a[k], R[2 * e], R[2 * e + 1]);
                }
            if ((t + i + 1) % RUN == 0) joined();
        }
    }
    joined();

    // The warps meet once: the eights of outputs are dealt out to them, and each adds up its own, always in the same order, and writes them.
#pragma unroll
    for (int e = 0; e < EIGHTS; e++) met[(warp * EIGHTS + e) * 32 + lane] = make_float4(sum[e][0], sum[e][1], sum[e][2], sum[e][3]);
    __syncthreads();
    if (!has0) return;
    for (int e = warp; e < EIGHTS; e += W) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int w = 0; w < W; w++) {
            const float4 o = met[(w * EIGHTS + e) * 32 + lane];
            v[0] += o.x, v[1] += o.y, v[2] += o.z, v[3] += o.w;
        }
#pragma unroll
        for (int two = 0; two < 2; two++) {
            if (!(two ? has1 : has0)) continue;
            const size_t at = (size_t)(two ? r1 : r0) * N + first + 8 * e + 2 * (lane & 3);
            if (wide) *(float2*)((float*)y + at) = make_float2(v[2 * two], v[2 * two + 1]);
            else *(__nv_bfloat162*)(y + at) = __floats2bfloat162_rn(v[2 * two], v[2 * two + 1]);
        }
    }
}

// The copy of a matrix of the layout `f`, a row block of 64 outputs a block: the bits that `Codes` gives.
template <class Fmt> __device__ __forceinline__ void unpack(const Fmt f, uint2* out, int K) {
    const int lane = threadIdx.x & 31, steps = K / 16;
    for (int s = threadIdx.x >> 5; s < steps; s += blockDim.x >> 5) {
        typename Fmt::St st;
        f.load(st, (int64_t)blockIdx.x * steps + s, lane);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            uint32_t R[4];
            rowtile::weights(f, st, q, R);
#pragma unroll
            for (int e = 0; e < 2; e++) out[((size_t)(8 * blockIdx.x + 2 * q + e) * steps + s) * 32 + lane] = make_uint2(R[2 * e], R[2 * e + 1]);
        }
    }
}

}  // namespace wholerows

// wholerows8* to wholerows64*: 8 to 64 outputs a block. A block of up to 16 outputs has 16 warps at most, of 128 registers a thread, so that two of eight warps share a processor; one of 32 or 64 has 8 at most.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define WHOLE_CODES(FMT, EIGHTS) \
    const int first = blockIdx.x * 8 * EIGHTS; \
    wholerows::body<wholerows::Codes<rowtile::FMT, EIGHTS>, EIGHTS>({rowtile::of((const rowtile::FMT*)nullptr, data, scales, base), first, K, (int)threadIdx.x & 31}, x, y, first, N, K, M, wide != 0, early != 0);
#define WHOLE_COPIED(FMT, EIGHTS) \
    const int first = blockIdx.x * 8 * EIGHTS; \
    wholerows::body<wholerows::Copied<EIGHTS>, EIGHTS>({data, first, K, (int)threadIdx.x & 31}, x, y, first, N, K, M, wide != 0, early != 0);
#define WHOLE_UNPACK(FMT) wholerows::unpack<rowtile::FMT>(rowtile::of((const rowtile::FMT*)nullptr, data, scales, base), (uint2*)copy, K);
#else
#define WHOLE_CODES(FMT, EIGHTS)
#define WHOLE_COPIED(FMT, EIGHTS)
#define WHOLE_UNPACK(FMT)
#endif
#define WHOLE_ROWS(NAME, READ, FMT, EIGHTS, THREADS) \
    extern "C" __global__ void __launch_bounds__(THREADS, 1) NAME(const unsigned char* data, const unsigned char* scales, const unsigned short* x, unsigned short* y, int N, int K, int M, unsigned base, int wide, int early) { \
        READ(FMT, EIGHTS) \
    }
WHOLE_ROWS(wholerows8l4, WHOLE_CODES, Int4, 1, 512)
WHOLE_ROWS(wholerows8l5, WHOLE_CODES, Int5, 1, 512)
WHOLE_ROWS(wholerows8l6, WHOLE_CODES, Int6, 1, 512)
WHOLE_ROWS(wholerows8l4h, WHOLE_CODES, Int4H2, 1, 512)
WHOLE_ROWS(wholerows16l4, WHOLE_CODES, Int4, 2, 512)
WHOLE_ROWS(wholerows16l5, WHOLE_CODES, Int5, 2, 512)
WHOLE_ROWS(wholerows16l6, WHOLE_CODES, Int6, 2, 512)
WHOLE_ROWS(wholerows16l4h, WHOLE_CODES, Int4H2, 2, 512)
WHOLE_ROWS(wholerows32l4, WHOLE_CODES, Int4, 4, 256)
WHOLE_ROWS(wholerows32l5, WHOLE_CODES, Int5, 4, 256)
WHOLE_ROWS(wholerows32l6, WHOLE_CODES, Int6, 4, 256)
WHOLE_ROWS(wholerows32l4h, WHOLE_CODES, Int4H2, 4, 256)
WHOLE_ROWS(wholerows64l4, WHOLE_CODES, Int4, 8, 256)
WHOLE_ROWS(wholerows64l5, WHOLE_CODES, Int5, 8, 256)
WHOLE_ROWS(wholerows64l6, WHOLE_CODES, Int6, 8, 256)
WHOLE_ROWS(wholerows64l4h, WHOLE_CODES, Int4H2, 8, 256)
// (the same of the copy, which is at `data` and has one form whatever the layout)
WHOLE_ROWS(wholerows8c, WHOLE_COPIED, any, 1, 512)
WHOLE_ROWS(wholerows16c, WHOLE_COPIED, any, 2, 512)
WHOLE_ROWS(wholerows32c, WHOLE_COPIED, any, 4, 256)
WHOLE_ROWS(wholerows64c, WHOLE_COPIED, any, 8, 256)
#undef WHOLE_ROWS
#undef WHOLE_CODES
#undef WHOLE_COPIED
// The copy of a matrix of N rows, N / 64 blocks, made where the model is loaded.
#define WHOLE_COPY(NAME, FMT) \
    extern "C" __global__ void __launch_bounds__(256, 1) NAME(const unsigned char* data, const unsigned char* scales, unsigned char* copy, int K, unsigned base) { \
        WHOLE_UNPACK(FMT) \
    }
WHOLE_COPY(wholecopy_l4, Int4)
WHOLE_COPY(wholecopy_l5, Int5)
WHOLE_COPY(wholecopy_l6, Int6)
WHOLE_COPY(wholecopy_l4h, Int4H2)
#undef WHOLE_COPY
#undef WHOLE_UNPACK
