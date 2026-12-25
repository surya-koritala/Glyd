// The products of 17 to 64 rows (on Hopper of 1 to 64: src/skinny.rs `tile_from`) on the four-, five- and six-bit block layouts (glyd-gpu/src/pack.rs): y [M, N] = x [M, K] W^T, the matrix cut in equal shares over all of the GPU's processors.
//
// After Marlin, vLLM's kernel for such products: csrc/quantization/marlin/marlin_template.h and marlin.cu of https://github.com/vllm-project/vllm, Apache License 2.0, Copyright (C) Marlin.2024 Elias Frantar,
// modified by Neural Magic, adapted from https://github.com/IST-DASLab/marlin. Taken from it: a block a processor; rows of x and weights both staged in shared memory a few stages ahead by asynchronous
// copies; every warp unpacking the weights it multiplies; the warps along the columns meeting in shared memory; the order of a stage's loads, copies, barrier and products; the places of x in shared memory that
// keep its reads out of each other's banks; and the mask and the exponent of a code in one instruction. Changed here: the weights in our packs' own steps, no second order of them stored; three widths and
// two forms of scale by one source; the tile's sides as parameters; a block's share one run of copies that goes on where a tile ends; and a tile that several blocks share added up from places of their own in the
// blocks' order, where Marlin adds under locks: the same sum in every run.
//
// A stage is 32 KW columns (KW warps of two steps, a run of scales each) of RBB row blocks of 64 outputs. The stages of all the matrix, row blocks first to last and columns within them, are shared out in equal
// runs: which ones a block has is a matter of the matrix and the GPU's processors, never of the rows of x, so that a row has the same bits beside 16 others and beside 63.

namespace rowtile {

constexpr uint32_t AT_ONCE = 4;  // the parts of a tile that are read at once

template <class Fmt> struct Step;  // the bytes of a step's codes: 16 columns of 64 outputs (the scales: 128 bytes a pair of steps)
template <> struct Step<glib::Int4> { static constexpr int BYTES = 512; };
template <> struct Step<glib::Int4H> { static constexpr int BYTES = 512; };
template <> struct Step<glib::Int5> { static constexpr int BYTES = 640; };
template <> struct Step<glib::Int6> { static constexpr int BYTES = 768; };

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

// The sizes of a tile of MT times 16 rows by RBB row blocks, KW warps along the columns and NB stages in shared memory; in pieces of 16 bytes.
template <class Fmt, int MT, int RBB, int KW, int NB> struct Tile {
    static constexpr int THREADS = 32 * RBB * KW, TM = 16 * MT;
    static constexpr int XR = 4 * KW, X = TM * XR, XN = (X + THREADS - 1) / THREADS;                                     // a row of x's columns of a stage, all of them, copies a thread
    static constexpr int SB = Step<Fmt>::BYTES / 16, WR = 2 * KW * SB, W = RBB * WR, WN = (W + THREADS - 1) / THREADS;  // a step's codes, a row block's, all of them, copies a thread
    static constexpr int SR = 8 * KW, S = RBB * SR, STAGE = X + W + S;                                                  // a row block's scales, all of them
    static constexpr int SUMS = 8 * 32 * RBB, PART = MT * SUMS;                                                         // a warp a row block's sums of 16 rows, and of the tile
    static constexpr int SHARED = 16 * (NB * STAGE + SUMS);
    static_assert(S <= THREADS && KW == 2);
};

// K a multiple of 32 KW, N of 64, M at most the tile's rows. parts: two of the tile's sums a block of the grid; done: two counts for each group of RBB row blocks, 0 before and after. wide: y of floats, the sums as they are.
template <class Fmt, int MT, int RBB, int KW, int NB>
__device__ __forceinline__ void tile_body(Fmt f, const unsigned short* __restrict__ x, unsigned short* __restrict__ y, int N, int K, int M, bool wide, float4* __restrict__ parts, int* __restrict__ done) {
    using C = Tile<Fmt, MT, RBB, KW, NB>;
    extern __shared__ int4 sh[];
    __shared__ int came;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rb = warp % RBB, kw = warp / RBB, RB = N / 64, G = (RB + RBB - 1) / RBB, S = K / (32 * KW);
    const uint32_t nb = gridDim.x, me = blockIdx.x, all = (uint32_t)(G * S);
    const auto cut = [&](uint32_t b) { return (int)(b * all / nb); };
    const int u0 = cut(me), u1 = cut(me + 1);
    if (u0 == u1) return;
    int g = u0 / S, s = u0 - g * S;

    // The copies: this thread's pieces of a stage, from places stepped on by a stage at a time (a group's stages are its row blocks' whole rows, so that the next group's begin RBB - 1 row blocks on).
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(sh);
    const int xr = tid / C::XR, xc = tid % C::XR, x_way = K / 8, w_way = K / 16 * C::SB, s_way = K / 32 * 8;
    const uint32_t x_to = base + 16 * (xr * C::XR + (xc ^ (xr & 7 & (C::XR - 1)))), w_to = base + 16 * (C::X + tid), s_to = base + 16 * (C::X + C::W + tid);
    const int4 *const x4 = (const int4*)x, *const w4 = (const int4*)f.data, *const s4 = (const int4*)f.scales;
    int fu = u0, fs = s, fg = g, x_at = xr * x_way + xc + s * C::XR, w_at = g * RBB * w_way + s * C::WR, s_at = (g * RBB + tid / C::SR) * s_way + s * C::SR + tid % C::SR, x_d[C::XN], w_d[C::WN];
    bool x_has[C::XN], w_has[C::WN], s_has;
#pragma unroll
    for (int i = 0; i < C::XN; i++) x_d[i] = i * (C::THREADS / C::XR) * x_way, x_has[i] = xr + i * (C::THREADS / C::XR) < (M < C::TM ? M : C::TM);
#pragma unroll
    for (int i = 0; i < C::WN; i++) w_d[i] = (tid + C::THREADS * i) / C::WR * w_way + (tid + C::THREADS * i) % C::WR;
    const auto group = [&]() {
#pragma unroll
        for (int i = 0; i < C::WN; i++) w_has[i] = tid + C::THREADS * i < C::W && fg * RBB + (tid + C::THREADS * i) / C::WR < RB;
        s_has = tid < C::S && fg * RBB + tid / C::SR < RB;
    };
    group();
    const auto fetch = [&](uint32_t to) {
        if (fu < u1) {
#pragma unroll
            for (int i = 0; i < C::XN; i++)
                if (x_has[i]) glib::cp_async16(x_to + to + 16 * i * C::THREADS, x4 + (x_at + x_d[i]), 16);
#pragma unroll
            for (int i = 0; i < C::WN; i++)
                if (w_has[i]) glib::cp_async16(w_to + to + 16 * i * C::THREADS, w4 + (w_at + w_d[i]), 16);
            if (s_has) glib::cp_async16(s_to + to, s4 + s_at, 16);
            fu++, x_at += C::XR, w_at += C::WR, s_at += C::SR;
            if (++fs == S) fs = 0, fg++, x_at -= x_way, w_at += (RBB - 1) * w_way, s_at += (RBB - 1) * s_way, group();
        }
        glib::cp_commit();
    };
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
    const auto load = [&](int k, uint32_t at) {
#pragma unroll
        for (int j = 0; j < MT; j++) glib::ldmatrix_x4(a[k][j], (k ? x_rd1 : x_rd) + at + 16 * 16 * C::XR * j);
        load_codes(st[k], w_rd + at + 16 * C::SB * k, lane);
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
            weights(f, st[k], q, R);
#pragma unroll
            for (int j = 0; j < MT; j++) {
                glib::mma16816(acc[j][2 * q], a[k][j], R[0], R[1]);
                glib::mma16816(acc[j][2 * q + 1], a[k][j], R[2], R[3]);
            }
        }
    };
    const int own = rb * 32 + lane;  // a lane's place among the sums of a warp a row block
    float4* const met = (float4*)(sh + NB * C::STAGE);

    zero();
#pragma unroll
    for (int i = 0; i < NB - 1; i++) fetch(16 * C::STAGE * i);
    wait();
    load(0, 0);
    uint32_t p = 0, before = 16 * C::STAGE * (NB - 1);  // the stage that is read, and the one before it, which is free for the copies: their places
    for (int u = u0; u < u1;) {
        const uint32_t next = p == 16 * C::STAGE * (NB - 1) ? 0 : p + 16 * C::STAGE;
        load(1, p);
        fetch(before);
        wait();
        products(0);
        load(0, next);
        products(1);
        before = p, p = next, u++;
        if (++s < S && u < u1) continue;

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
            if (g * RBB + r >= RB) return;
            const int o0 = (g * RBB + r) * 64 + 32 * h + (lane & 3) * 2;
#pragma unroll
            for (int two = 0; two < 2; two++) {
                const int m = j * 16 + (lane >> 2) + two * 8;
                if (m >= M) continue;
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const size_t at = (size_t)m * N + o0 + i * 8;
                    if (wide) *(float2*)((float*)y + at) = make_float2(v[i][2 * two], v[i][2 * two + 1]);
                    else *(__nv_bfloat162*)(y + at) = __floats2bfloat162_rn(v[i][2 * two], v[i][2 * two + 1]);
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
        if (s == S) s = 0, g++;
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
