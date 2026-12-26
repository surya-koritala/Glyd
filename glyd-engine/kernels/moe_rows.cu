// The sparse experts' kernels (included by engine.cu after moe.cu; src/moe_rows.rs runs them): the second product of a relu squared expert for the neurons that are not zero. After relu squared 92% of an expert's
// 2,688 activations are exactly 0 for a token (benchmarks/weights/offload-probe-2026-10-10), and a zero activation needs no column of the down matrix: an expert's output is the sum over the neurons n that are
// not zero of a_n times down's column n, which the row layout (glyd-gpu's pack_rows) holds as a row of its own, the weights of neuron n to all the outputs, in runs of 32 with a bf16 scale each. The weights
// are those of the block layouts, decoded as they decode a pair (the library's Int4, Int5 and Int6: (128 + u) as a bf16 pair, less 128 + bias, times the run's scale, two bf16x2 instructions): round_bf16((u - bias) s)
// for a code u and its run's scale s, so that a product a_n w is exact in fp32; the sums are fp32, in an order of their own (not the tensor cores').
//
// moe_down_rows{4,5,6} (a block a pair and 1,024 outputs) and moe_down_rows_shared{4,5,6} (a block a pair and 1,024 / share outputs, share 2, 4 or 8): the pair's activations (row i of the first product's output, in
// the plan's order, relu squared applied) are listed in order, the neurons whose bf16 is not zero, in shared memory; the block's warps take every 8th neuron of the list and add, for each, the neuron's row times the
// activation into the 32 / share outputs a lane has (a run of 32, or a part of one, whose codes and scale it reads by itself); the warps' sums are added in shared memory in the warps' order and written to
// part [pair j][hidden] (fp32). Blocks share a pair by its outputs, never by its neurons: an output's sum is the same adds in the same order whatever the share, which the launcher picks by the pairs of the call
// (src/moe_rows.rs `share_for`), so a row's bits do not follow the rows beside it. What sharing costs is the list, made again by every block of the pair. A lane with fewer outputs has more neurons loaded at once.
// Nothing here depends on the values but through the list: the grid is fixed by the tokens, so a decode step captures into a CUDA graph; and nothing is added in an order
// that depends on timing (no atomics): a launch gives the same bits every time.
// moe_rows_sum (a block 64 outputs of a token): y [token][o] = bf16 of the sum over the token's choices c (ids[token k + c], the router's: an expert, else none), in order within four groups of them, of weight[c]
// times the choice's sums in part (those that an earlier launch for the layer's other pairs wrote, where the expert cache computes a layer in waves), and then extra [token][o] (fp32; none where extra is
// null): the sums of the pairs that the host computed for experts that are not in the cache's places, which those pairs' ids (not an expert here: -1) leave out of the groups. One rounding.
//
// The grid of moe_down_rows: (pairs, hidden / 1,024 rounded up), of moe_down_rows_shared: (pairs, hidden / (1,024 / share) rounded up); 256 threads; the pairs in the plan's order (a block past the plan's pairs does nothing; a pair routed nowhere is not in the plan).

#define MOE_ROWS_WARPS 8         // warps a block
#define MOE_ROWS_OUT 1024        // outputs a block takes where a pair is not shared: a warp's 32 lanes, each a run of 32
#define MOE_ROWS_MAX_INTER 4096  // neurons a block lists (a word each in shared memory)
#define MOE_ROWS_UNROLL 4        // neurons a warp has loaded before it decodes them (times the share, 16 at most)

static_assert(MOE_ROWS_MAX_INTER * 4 <= MOE_ROWS_WARPS * (MOE_ROWS_OUT + 32) * 4, "the list of neurons fits the shared memory the warps' sums use");
static_assert(MOE_ROWS_MAX_INTER <= MOE_ROWS_WARPS * 32 * 2 * 8, "a thread holds at most 2 chunks of 8 activations");
static_assert(MOE_ROWS_MAX_INTER <= 65536, "a neuron is the low 16 bits of its entry in the list");

// One block of moe_down_rows (SHARE 1) or of moe_down_rows_shared for BITS (4, 5 or 6) a code. a: the first product's rows [pairs, inter] bf16 after relu squared; plan: Lib::moe_way's [2 + 2 E + pairs] int32; ids: [tokens, k] int64, the place of pair j's
// expert in data and scales (the expert's own number where they hold every expert, else the expert cache's place for it); data and scales: the experts' (or places') codes and scales, `data_stride` and `scale_stride`
// bytes apart; part: [pairs][hidden] fp32. hidden a multiple of 32, inter of 8, at most MOE_ROWS_MAX_INTER.
template <int BITS, int SHARE>
__device__ __forceinline__ void moe_down_rows_t(unsigned char* smem, int* warp_total, int* listed, const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales,
                                                long long data_stride, long long scale_stride, float* part, int E, int inter, int hidden) {
    constexpr int BIAS = 1 << (BITS - 1);  // a code u stands for (u - BIAS) s
    constexpr int HI = 4 * (BITS - 4);     // bytes of high bits a run has (none, one word, two)
    constexpr int W = 32 / SHARE;          // outputs a lane has
    constexpr int WORDS = W > 8 ? W / 8 : 1;  // the words of low bits they are in
    constexpr int OUT = MOE_ROWS_OUT / SHARE;
    constexpr int BANK = 32 * (W + 1);     // a warp's sums in shared memory: [lane * (W + 1) + place], a lane's outputs apart from the next lane's banks
    constexpr int AHEAD = MOE_ROWS_UNROLL * (SHARE < 4 ? SHARE : 4);
    unsigned* list = reinterpret_cast<unsigned*>(smem);
    float* red = reinterpret_cast<float*>(smem);
    const int i = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int hits = plan[0];
    if (i >= plan[1 + E + hits]) return;  // (the whole block: no pair this far down the plan)
    const int j = plan[2 + 2 * E + i];
    const long long e = ids[j];
    // ---- the pair's neurons that are not zero, in order: a thread takes consecutive chunks of 8 activations, the block counts them in thread order
    const int nchunk = inter >> 3, per = (nchunk + MOE_ROWS_WARPS * 32 - 1) / (MOE_ROWS_WARPS * 32);
    const uint4* arow = reinterpret_cast<const uint4*>(a + (size_t)i * inter);
    uint4 held[2];  // (inter at most MOE_ROWS_MAX_INTER: a thread takes at most 2 chunks)
    int mine = 0;
#pragma unroll
    for (int c = 0; c < 2; c++) {
        const int ci = tid * per + c;
        uint4 v = {0u, 0u, 0u, 0u};
        if (c < per && ci < nchunk) v = arow[ci];
        held[c] = v;
        const unsigned w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int q = 0; q < 4; q++) mine += ((w4[q] & 0x7fffu) != 0u) + ((w4[q] & 0x7fff0000u) != 0u);
    }
    int x = mine;  // the inclusive sum over the block's threads: within the warp, then over the warps' totals
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += v;
    }
    if (lane == 31) warp_total[warp] = x;
    __syncthreads();
    int at = x - mine;
    for (int w = 0; w < warp; w++) at += warp_total[w];
    if (tid == MOE_ROWS_WARPS * 32 - 1) *listed = at + mine;
#pragma unroll
    for (int c = 0; c < 2; c++) {
        const unsigned w4[4] = {held[c].x, held[c].y, held[c].z, held[c].w};
#pragma unroll
        for (int q = 0; q < 4; q++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const unsigned bits = h ? w4[q] >> 16 : w4[q] & 0xffffu;
                if ((bits & 0x7fffu) != 0u) list[at++] = (unsigned)((tid * per + c) * 8 + 2 * q + h) | (bits << 16);
            }
    }
    __syncthreads();
    const int count = *listed;
    // ---- this lane's outputs, a run of 32 or a part of one: the codes and the scale of each listed neuron's row, added in
    const int first = blockIdx.y * OUT + lane * W, runs = hidden >> 5, run = first >> 5;
    const int in_run = first & 31, pair0 = in_run >> 1;  // (the lane's first output in its run, and the pair of weights it begins)
    const bool live = first < hidden;
    const size_t rstride = (size_t)((runs * (16 + HI) + 15) & ~15);  // a row's bytes of codes
    const unsigned char* drow = data + e * data_stride;
    const unsigned char* srow = scales + e * scale_stride;
    float acc[W];
#pragma unroll
    for (int q = 0; q < W; q++) acc[q] = 0.f;
    const unsigned off_bits = 0x43004300u | ((unsigned)BIAS * 0x00010001u);  // (128 + BIAS in both halves)
    const __nv_bfloat162 off2 = *reinterpret_cast<const __nv_bfloat162*>(&off_bits);
    constexpr int step = MOE_ROWS_WARPS;
    for (int m0 = warp; m0 < count; m0 += AHEAD * step) {
        unsigned lo[AHEAD][WORDS];
        unsigned hi[AHEAD][2];
        unsigned sc[AHEAD], ent[AHEAD];
#pragma unroll
        for (int u = 0; u < AHEAD; u++) {  // (all the loads first)
            const int m = m0 + u * step;
            ent[u] = m < count ? list[m] : 0u;
#pragma unroll
            for (int w = 0; w < WORDS; w++) lo[u][w] = 0u;
            hi[u][0] = hi[u][1] = 0u;
            sc[u] = 0u;
            if (m < count && live) {
                const size_t n = ent[u] & 0xffffu;
                const unsigned char* row = drow + n * rstride;
                const unsigned char* own = row + 16 * run + 4 * (in_run >> 3);
                if (WORDS == 4) {
                    const uint4 v = *reinterpret_cast<const uint4*>(own);
                    lo[u][0] = v.x, lo[u][1 % WORDS] = v.y, lo[u][2 % WORDS] = v.z, lo[u][3 % WORDS] = v.w;
                } else if (WORDS == 2) {
                    const uint2 v = *reinterpret_cast<const uint2*>(own);
                    lo[u][0] = v.x, lo[u][1 % WORDS] = v.y;
                } else {
                    lo[u][0] = *reinterpret_cast<const unsigned*>(own);
                }
                if (BITS == 5) hi[u][0] = *reinterpret_cast<const unsigned*>(row + 16 * runs + HI * run);
                if (BITS == 6) {  // (a word for each 16 of the run's weights)
                    hi[u][0] = *reinterpret_cast<const unsigned*>(row + 16 * runs + HI * run + 4 * (in_run >> 4));
                    if (W == 32) hi[u][1] = *reinterpret_cast<const unsigned*>(row + 16 * runs + HI * run + 4);
                }
                sc[u] = *reinterpret_cast<const unsigned short*>(srow + n * runs * 2 + 2 * run);
            }
        }
#pragma unroll
        for (int u = 0; u < AHEAD; u++) {
            if (m0 + u * step >= count || !live) continue;
            const float av = __uint_as_float(ent[u] & 0xffff0000u);
            const unsigned scale_bits = sc[u] | (sc[u] << 16);  // (the run's scale in both halves)
            const __nv_bfloat162 scale2 = *reinterpret_cast<const __nv_bfloat162*>(&scale_bits);
#pragma unroll
            for (int q = 0; q < W / 2; q++) {  // pair p: weights 2p and 2p + 1 of the run, as the block layouts decode a pair: (128 + u) as a bf16 pair, less 128 + BIAS (exact), times the scale, rounded once
                const int p = pair0 + q;
                unsigned x = 0x43004300u | ((lo[u][q >> 2] >> (4 * (p & 3))) & 0x000F000Fu);
                if (BITS == 5) x |= ((hi[u][0] >> p) & 0x00010001u) << 4;
                if (BITS == 6) x |= ((hi[u][W == 32 ? q >> 3 : 0] >> (2 * (p & 7))) & 0x00030003u) << 4;
                const __nv_bfloat162 w2 = __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&x), off2), scale2);
                const unsigned wb = *reinterpret_cast<const unsigned*>(&w2);
                acc[2 * q] = fmaf(av, __uint_as_float(wb << 16), acc[2 * q]);
                acc[2 * q + 1] = fmaf(av, __uint_as_float(wb & 0xffff0000u), acc[2 * q + 1]);
            }
        }
    }
    // ---- the warps' sums added in the warps' order, and the block's written
    __syncthreads();  // (the list is dead)
    if (live) {
#pragma unroll
        for (int q = 0; q < W; q++) red[warp * BANK + lane * (W + 1) + q] = acc[q];
    }
    __syncthreads();
    for (int o = tid; o < OUT; o += MOE_ROWS_WARPS * 32) {
        const int out = blockIdx.y * OUT + o;
        if (out >= hidden) break;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < MOE_ROWS_WARPS; w++) sum += red[w * BANK + (o / W) * (W + 1) + o % W];
        part[(size_t)j * hidden + out] = sum;
    }
}

// A pair that is one block's. The shared memory: the list of neurons (a word each: the neuron, then the activation's bf16) and, where it is dead, the warps' sums.
template <int BITS>
__device__ __forceinline__ void moe_down_rows_one(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part, int E,
                                                  int inter, int hidden) {
    __shared__ __align__(16) unsigned char smem[MOE_ROWS_WARPS * (MOE_ROWS_OUT + 32) * 4];
    __shared__ int warp_total[MOE_ROWS_WARPS];
    __shared__ int listed;
    moe_down_rows_t<BITS, 1>(smem, warp_total, &listed, a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden);
}

// A pair that `share` blocks (2, 4 or 8) take by its outputs. The shared memory is that of the form with the most outputs a lane.
template <int BITS>
__device__ __forceinline__ void moe_down_rows_many(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part, int E,
                                                   int inter, int hidden, int share) {
    constexpr int WORDS = MOE_ROWS_WARPS * (MOE_ROWS_OUT / 2 + 32);
    static_assert(MOE_ROWS_MAX_INTER <= WORDS, "the list of a pair's neurons fits");
    __shared__ __align__(16) unsigned char smem[WORDS * 4];
    __shared__ int warp_total[MOE_ROWS_WARPS];
    __shared__ int listed;
    if (share == 2) moe_down_rows_t<BITS, 2>(smem, warp_total, &listed, a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden);
    else if (share == 4) moe_down_rows_t<BITS, 4>(smem, warp_total, &listed, a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden);
    else moe_down_rows_t<BITS, 8>(smem, warp_total, &listed, a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden);
}

extern "C" __global__ void __launch_bounds__(256) moe_down_rows4(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part,
                                                                 int E, int inter, int hidden) {
    waits_first();
    moe_down_rows_one<4>(a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_rows5(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part,
                                                                 int E, int inter, int hidden) {
    waits_first();
    moe_down_rows_one<5>(a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_rows6(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part,
                                                                 int E, int inter, int hidden) {
    waits_first();
    moe_down_rows_one<6>(a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_rows_shared4(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part,
                                                                        int E, int inter, int hidden, int share) {
    waits_first();
    moe_down_rows_many<4>(a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden, share);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_rows_shared5(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part,
                                                                        int E, int inter, int hidden, int share) {
    waits_first();
    moe_down_rows_many<5>(a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden, share);
}
extern "C" __global__ void __launch_bounds__(256) moe_down_rows_shared6(const bf16* a, const int* plan, const long long* ids, const unsigned char* data, const unsigned char* scales, long long data_stride, long long scale_stride, float* part,
                                                                        int E, int inter, int hidden, int share) {
    waits_first();
    moe_down_rows_many<6>(a, plan, ids, data, scales, data_stride, scale_stride, part, E, inter, hidden, share);
}

// y [T, hidden] (bf16) = for each token the sum over its k choices c (ids[t k + c] an expert; outside 0 to E - 1: none) of wts[t k + c] times part [t k + c][o], plus extra [t][o] where extra is
// not null. Block (token, 64 outputs), 256 threads: four groups of 64, group g taking the choices g, g + 4, ...; the groups' sums are added in order, then extra (one rounding at the end).
extern "C" __global__ void __launch_bounds__(256) moe_rows_sum(const float* part, const float* wts, const long long* ids, bf16* y, int E, int k, int hidden, const float* extra) {
    waits_first();
    __shared__ float groups[4][64];
    const int t = blockIdx.x, g = threadIdx.x >> 6, o = blockIdx.y * 64 + (threadIdx.x & 63);
    float acc = 0.f;
    if (o < hidden)
        for (int c = g; c < k; c += 4) {
            const long long e = ids[(size_t)t * k + c];
            if (e < 0 || e >= E) continue;
            acc += part[((size_t)t * k + c) * hidden + o] * wts[(size_t)t * k + c];
        }
    groups[g][threadIdx.x & 63] = acc;
    __syncthreads();
    if (g == 0 && o < hidden) {
        float v = ((groups[0][o & 63] + groups[1][o & 63]) + groups[2][o & 63]) + groups[3][o & 63];
        if (extra) v += extra[(size_t)t * hidden + o];
        y[(size_t)t * hidden + o] = f2b(v);
    }
}
