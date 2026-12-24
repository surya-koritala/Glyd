// The products a step's time is spent in, made for speed: kernels.metal's and formats.metal's products are the plain ones beside them, for every layout and
// any number of tokens. One kernel for a kind of layout, whatever the model: the sizes are arguments, the variants templates over the codes' bits and the
// tokens at once.
//
// A few tokens (a step that writes) are bounded by the memory's rate, so a weight is read once, decoded in registers and multiplied there: no tile. Many
// (a prompt's chunk) are bounded by the arithmetic: a tile of decoded weights serves every token of the chunk, by products of 8 x 8 matrices.
#include <metal_stdlib>
using namespace metal;

// The words of one step that lane l holds, of a block layout of `BITS` (six, five or four): the low four bits of its 32 codes in two pairs of words (rows
// 8n + g for n 0-3, then 4-7), the high bits, where the layout has them, before those. In half-words: the first of a word is the weights of jl = 0.
template <uint BITS> struct GqLane {
    ushort4 low[2];
    ushort2 high[2];

    GqLane(device const uchar* step, uint l) {
        device const ushort4* lows = (device const ushort4*)(step + 128 * (BITS - 4));
        low[0] = lows[l];
        low[1] = lows[32 + l];
        high[0] = BITS > 4 ? ((device const ushort2*)step)[l] : 0;
        high[1] = BITS > 5 ? ((device const ushort2*)step)[32 + l] : high[0];
    }

    // The codes of column 8 jh + 2t + jl at the lane's rows n = 4 `half_` to 4 `half_` + 3.
    ushort4 codes(uint half_, uint jh, uint jl) const {
        ushort4 word = ushort4(low[half_][jl], low[half_][jl], low[half_][2 + jl], low[half_][2 + jl]);
        ushort4 u = (word >> (ushort4(0, 8, 0, 8) + ushort(4 * jh))) & 15;
        if (BITS == 6) u |= ((ushort4(high[half_][jl]) >> (ushort4(0, 4, 8, 12) + ushort(2 * jh))) & 3) << 4;
        if (BITS == 5) u |= ((ushort4(high[0][jl]) >> (ushort4(0, 2, 4, 6) + ushort(8 * half_ + jh))) & 1) << 4;
        return u;
    }
};

// The weights of `codes` whose scales are s: the bf16 nearest to (code - 2^(BITS - 1)) s, ties to even, as formats.metal's `gq_round`. By a product and a
// fused step, which take a fraction of the time of a float made a bfloat: with w = code - 2^(BITS - 1), w s has 14 bits at most and 65537 s has 24, so
// w (65537 s) = 65536 w s + w s is rounded once, at the last bit a bf16 keeps of w s (a tie goes to the even one: 65536 w s has no bit there), and taking
// 65536 w s off again is exact. So for every scale from 2^-97 to 2^103.
template <uint BITS> inline float4 gq_weights(ushort4 codes, float4 s) {
    float4 w = float4(codes) - float(1u << (BITS - 1));
    return fma(w, s * -65536.0f, w * (s * 65537.0f));
}

// The most SIMD groups of a group of gq_few: each a part of the columns.
constant uint GQ_PARTS = 8;

// y[t, o] = sum_k x[t, k] W[o, k] for up to `TOKENS` tokens a group, W [O, K] in a block layout of `BITS`. Groups (O / 64, ceil(T / TOKENS)), each of up to
// GQ_PARTS SIMD groups: a group's 64 rows, the columns cut in as many even parts (whole runs of 32) as it has SIMD groups, their sums added in order. A lane
// sums its 8 rows over its 4 columns of each step; the four lanes of a row are added at the end of the part.
template <uint BITS, uint TOKENS>
kernel void gq_few(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                   device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                   uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]],
                   uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup float sums[GQ_PARTS][TOKENS][64];
    uint g = l / 4, t = l % 4, runs = K / 32, first = at.y * TOKENS;
    ulong block = (ulong)at.x * runs;
    float4 sum[TOKENS][2];
    device const float* row[TOKENS];
    for (uint i = 0; i < TOKENS; i++) {
        sum[i][0] = sum[i][1] = 0.0f;
        // (a group of fewer tokens than it takes runs its last again, and writes it once)
        row[i] = x + (ulong)min(first + i, T - 1) * K + 2 * t;
    }
    for (uint r = part * runs / parts; r < (part + 1) * runs / parts; r++) {
        device const packed_bfloat4* scale = (device const packed_bfloat4*)(scales + (block + r) * 64 + 8 * g);
        float4 s[2] = {float4(bfloat4(scale[0])), float4(bfloat4(scale[1]))};
        for (uint h = 0; h < 2; h++) {
            GqLane<BITS> lane(data + (2 * (block + r) + h) * (128 * BITS), l);
            for (uint c = 0; c < 4; c++) {
                float4 w0 = gq_weights<BITS>(lane.codes(0, c / 2, c % 2), s[0]), w1 = gq_weights<BITS>(lane.codes(1, c / 2, c % 2), s[1]);
                for (uint i = 0; i < TOKENS; i++) {
                    float v = row[i][32 * r + 16 * h + 8 * (c / 2) + c % 2];
                    sum[i][0] = fma(w0, v, sum[i][0]);
                    sum[i][1] = fma(w1, v, sum[i][1]);
                }
            }
        }
    }
    for (uint i = 0; i < TOKENS; i++) {
        for (uint half_ = 0; half_ < 2; half_++) {
            float4 v = sum[i][half_];
            v += simd_shuffle_xor(v, 1);
            v += simd_shuffle_xor(v, 2);
            if (t == 0)
                for (uint n = 0; n < 4; n++) sums[part][i][32 * half_ + 8 * n + g] = v[n];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    for (uint i = 0; i < min(TOKENS, T - first); i++) {
        float2 v = 0.0f;
        for (uint q = 0; q < parts; q++) v += float2(sums[q][i][l], sums[q][i][32 + l]);
        device float* out = y + (ulong)(first + i) * O + 64 * at.x;
        out[l] = v[0];
        out[32 + l] = v[1];
    }
}
#define GQ_FEW(BITS, TOKENS) \
    template [[host_name("gq_few_" #BITS "_" #TOKENS)]] kernel void gq_few<BITS, TOKENS>( \
        device const float*, device const uchar*, device const bfloat*, device float*, constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
GQ_FEW(6, 1) GQ_FEW(6, 2) GQ_FEW(6, 4) GQ_FEW(5, 1) GQ_FEW(5, 2) GQ_FEW(5, 4) GQ_FEW(4, 1) GQ_FEW(4, 2) GQ_FEW(4, 4)

// A tile: the weights of 64 rows and 16 columns, a column after another, as f32.
constant uint TILE = 64 * 16;

// The most SIMD groups of a group of the products of many tokens, each with a tile of its own.
constant uint TILES = 4;

// Lane l's 32 weights of step `step` (64 rows, 16 columns) of W put in the step's tile: W in a block layout of `BITS`, or (`BITS` 16) dense bf16 of K
// columns, whose rows are cut in 64s as a pack's are.
template <uint BITS> inline void fill(threadgroup float* tile, device const uchar* data, device const bfloat* scales, uint K, ulong block, uint step, uint l) {
    if (BITS == 16) {
        // (a lane the 16 columns of two rows)
        for (uint h = 0; h < 2; h++) {
            device const bfloat* row = (device const bfloat*)data + (block * 64 + 32 * h + l) * K + 16 * step;
            for (uint c = 0; c < 16; c++) tile[64 * c + 32 * h + l] = float(row[c]);
        }
        return;
    }
    uint g = l / 4, t = l % 4;
    ulong at = block * (K / 16) + step;
    device const packed_bfloat4* scale = (device const packed_bfloat4*)(scales + (at / 2) * 64 + 8 * g);
    GqLane<BITS> lane(data + at * (128 * BITS), l);
    for (uint half_ = 0; half_ < 2; half_++) {
        float4 s = float4(bfloat4(scale[half_]));
        for (uint c = 0; c < 4; c++) {
            float4 w = gq_weights<BITS>(lane.codes(half_, c / 2, c % 2), s);
            threadgroup float* column = tile + 64 * (8 * (c / 2) + 2 * t + c % 2) + 32 * half_ + g;
            for (uint n = 0; n < 4; n++) column[8 * n] = w[n];
        }
    }
}

// y[t, o] = sum_k x[t, k] W[o, k] for the tokens of a prompt, W as `fill` takes it, O a multiple of 64, K of 16, T at least 8. Groups (O / 64, T / (8 EIGHTS
// SIMD groups)) of 1 to TILES SIMD groups: a group's 64 rows for 8 `EIGHTS` tokens a SIMD group. The SIMD groups each decode one step of as many in a row,
// then each multiplies all of those steps by its own tokens: a weight is decoded once for every token of the group. The loops over a SIMD group's
// matrices are unrolled: they are its registers, and ones taken by a number known only as it runs are kept in memory (measured six times slower).
template <uint BITS, uint EIGHTS>
kernel void many(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                 device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                 uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]], uint me [[simdgroup_index_in_threadgroup]],
                 uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float tiles[TILES][TILE];
    uint steps = K / 16, first = (at.y * groups + me) * 8 * EIGHTS;
    simdgroup_float8x8 sum[EIGHTS][8];
    device const float* in[EIGHTS];
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++) {
        // (eight tokens of which some are past the last: the last eight, those that another eight has not written again; all past it: not written)
        in[e] = x + (ulong)min(first + 8 * e, T - 8) * K;
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) sum[e][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (uint step = 0; step < steps; step += groups) {
        if (step + me < steps) fill<BITS>(tiles[me], data, scales, K, at.x, step + me, l);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // (eight columns of the tiles at a time)
        for (uint i = 0; i < 2 * min(groups, steps - step); i++) {
            simdgroup_float8x8 a[EIGHTS], w;
#pragma clang loop unroll(full)
            for (uint e = 0; e < EIGHTS; e++) simdgroup_load(a[e], in[e] + 16 * step + 8 * i, K);
#pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                simdgroup_load(w, tiles[i / 2] + 512 * (i % 2) + 8 * r, 64);
#pragma clang loop unroll(full)
                for (uint e = 0; e < EIGHTS; e++) simdgroup_multiply_accumulate(sum[e][r], a[e], w, sum[e][r]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++) {
        uint from = first + 8 * e;
        if (from >= T) continue;
        if (from + 8 <= T) {
#pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) simdgroup_store(sum[e][r], y + (ulong)from * O + 64 * at.x + 8 * r, O);
            continue;
        }
        // (by way of the group's tile, which no step reads any more: the rows from `from` on alone)
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) simdgroup_store(sum[e][r], tiles[me] + 8 * r, 64);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = l; i < 512; i += 32) {
            uint row = T - 8 + i / 64;
            if (row >= from) y[(ulong)row * O + 64 * at.x + i % 64] = tiles[me][i];
        }
    }
}
#define MANY(BITS, EIGHTS) \
    template [[host_name("many_" #BITS "_" #EIGHTS)]] kernel void many<BITS, EIGHTS>( \
        device const float*, device const uchar*, device const bfloat*, device float*, constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
MANY(6, 1) MANY(6, 2) MANY(6, 4) MANY(5, 1) MANY(5, 2) MANY(5, 4) MANY(4, 1) MANY(4, 2) MANY(4, 4) MANY(16, 1) MANY(16, 2) MANY(16, 4)

// y[t, o] = sum_k x[t, k] W[o, k] for up to `TOKENS` tokens a group, W [O, K] dense bf16, K a multiple of 4. Groups (ceil(O / ROWS), ceil(T / TOKENS)) of
// up to GQ_PARTS SIMD groups: a group's `ROWS` rows, the columns cut in as many even parts (whole runs of 128) as it has SIMD groups, their sums added in order.
constant uint ROWS = 8;
template <uint TOKENS>
kernel void dense_few(device const float* x [[buffer(0)]], device const packed_bfloat4* w [[buffer(1)]], device float* y [[buffer(3)]],
                      constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                      uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]],
                      uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup float sums[GQ_PARTS][TOKENS][ROWS];
    uint fours = K / 4, runs = (fours + 31) / 32, first = at.y * TOKENS, row0 = at.x * ROWS;
    float sum[TOKENS][ROWS];
    for (uint i = 0; i < TOKENS; i++)
        for (uint r = 0; r < ROWS; r++) sum[i][r] = 0.0f;
    for (uint k = 32 * (part * runs / parts) + l; k < min(32 * ((part + 1) * runs / parts), fours); k += 32) {
        float4 in[TOKENS];
        for (uint i = 0; i < TOKENS; i++) in[i] = float4(((device const packed_float4*)(x + (ulong)min(first + i, T - 1) * K))[k]);
        for (uint r = 0; r < ROWS; r++) {
            float4 v = float4(bfloat4(w[(ulong)min(row0 + r, O - 1) * fours + k]));
            for (uint i = 0; i < TOKENS; i++) sum[i][r] += dot(in[i], v);
        }
    }
    for (uint i = 0; i < TOKENS; i++)
        for (uint r = 0; r < ROWS; r++) {
            float v = simd_sum(sum[i][r]);
            if (l == 0) sums[part][i][r] = v;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0 || l >= min(ROWS, O - row0)) return;
    for (uint i = 0; i < min(TOKENS, T - first); i++) {
        float v = 0.0f;
        for (uint q = 0; q < parts; q++) v += sums[q][i][l];
        y[(ulong)(first + i) * O + row0 + l] = v;
    }
}
#define DENSE_FEW(TOKENS) \
    template [[host_name("dense_few_" #TOKENS)]] kernel void dense_few<TOKENS>( \
        device const float*, device const packed_bfloat4*, device float*, constant uint&, constant uint&, constant uint&, uint3, uint, uint, uint);
DENSE_FEW(1) DENSE_FEW(2) DENSE_FEW(4)
