// The products a step's time is spent in, made for speed: kernels.metal's and formats.metal's products are the plain ones beside them, for every layout and
// any number of tokens. One kernel for a kind of layout, whatever the model: the sizes are arguments, the variants templates over the codes' bits (16: dense
// bf16) and the tokens at once.
//
// The tokens of a step that writes (`few`, `own`) have one order of adding, so that a token's product has the same bits whatever runs beside it: a row's
// columns are cut in P parts (whole runs of 32, R of them: part p from run p R / P to run (p + 1) R / P, rounded down; columns past the last whole run are
// the last part's); a part's sum is one chain of fused multiply-adds from zero, column after column; the parts' sums are added in order, to zero. P is the
// matrix's alone (`parts_of`, gpu.rs). A product of 8 x 8 matrices added to a sum is that chain too.
//
// `few`: a weight is read once, decoded in registers and multiplied there: no tile. `own`: a SIMD group a part, each with a tile of decoded weights that
// serves its 8 or 16 tokens. `many` (a prompt's chunk): SIMD groups that decode for one another, so that a tile serves up to 128 tokens, in one chain.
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
template <uint BITS, typename V> inline V gq_weights(V codes, V s) {
    V w = codes - float(1u << (BITS - 1));
    return fma(w, s * -65536.0f, w * (s * 65537.0f));
}

// The parts' sums of a group's rows (`HIGH` a token, TOKENS tokens a part) added in order and written: each lane of one SIMD group its rows.
template <uint HIGH, uint TOKENS>
inline void join(threadgroup const float* sums, device float* y, uint O, uint T, uint block, uint first, uint parts, uint l) {
    for (uint i = 0; i < min(TOKENS, T - first); i++)
        for (uint o = l; o < min(HIGH, O - HIGH * block); o += 32) {
            float v = 0.0f;
            for (uint p = 0; p < parts; p++) v += sums[(p * TOKENS + i) * HIGH + o];
            y[(ulong)(first + i) * O + HIGH * block + o] = v;
        }
}

// Up to `TOKENS` tokens a group by a block layout of `BITS` [O, K]. Groups (O / 64, ceil(T / TOKENS)) of P SIMD groups, each a part of the columns of the
// group's 64 rows; a lane has two rows and all their columns. sums: P TOKENS 64 floats.
template <uint BITS, uint TOKENS>
kernel void few(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                threadgroup float* sums [[threadgroup(0)]], uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    // (the lane's rows: 8 n + g for the two n of its pair in its half of the block)
    uint g = l / 4, q = l % 4, half_ = q / 2, pair = q % 2, runs = K / 32, first = at.y * TOKENS, from = part * runs / parts, to = (part + 1) * runs / parts;
    ulong start = (ulong)at.x * runs + from;
    // A step: the low four bits of its codes in words of two rows and two columns each way, the bits above, where the layout has them, before those.
    device const uint* words = (device const uint*)(data + 2 * start * (128 * BITS));
    device const packed_bfloat2* scale = (device const packed_bfloat2*)(scales + start * 64) + 4 * g + q;
    uint low0 = 32 * (BITS - 4) + 2 * (32 * half_ + 4 * g) + pair, high0 = (BITS == 6 ? 32 * half_ : 0) + 4 * g;
    uint shift = BITS == 6 ? 8 * pair : 8 * half_ + 4 * pair;
    float2 sum[TOKENS];
    device const float* in[TOKENS];
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++) {
        sum[i] = 0.0f;
        // (a group of fewer tokens than it takes runs its last again, and writes it once)
        in[i] = x + (ulong)min(first + i, T - 1) * K + 32 * from + (TOKENS == 1 ? 4 * q : l);
    }
    for (uint r = 0; r < to - from; r++) {
        float2 s = float2(bfloat2(scale[32 * r]));
        float own[TOKENS];
#pragma clang loop unroll(full)
        for (uint i = 0; i < TOKENS; i++) own[i] = in[i][32 * r];
#pragma clang loop unroll(full)
        for (uint h = 0; h < 2; h++) {
            // (one token's values go round in fours: a lane of each four lanes has read four of the step's sixteen)
            float4 fours[4];
            if (TOKENS == 1) {
                float4 mine = float4(((device const packed_float4*)(in[0] + 32 * r + 16 * h))[0]);
#pragma clang loop unroll(full)
                for (uint c = 0; c < 4; c++) fours[c] = quad_broadcast(mine, ushort(c));
            }
            uint low[4], high[4], step = (2 * r + h) * (32 * BITS);
#pragma clang loop unroll(full)
            for (uint t = 0; t < 4; t++) {
                low[t] = words[step + low0 + 2 * t];
                high[t] = BITS > 4 ? words[step + high0 + t] >> shift : 0;
            }
#pragma clang loop unroll(full)
            for (uint c = 0; c < 16; c++) {
                uint jh = c / 8, t = c % 8 / 2, jl = c % 2;
                uint2 u = uint2(extract_bits(low[t], 16 * jl + 4 * jh, 4), extract_bits(low[t], 16 * jl + 8 + 4 * jh, 4));
                if (BITS == 6) u |= uint2(extract_bits(high[t], 16 * jl + 2 * jh, 2), extract_bits(high[t], 16 * jl + 4 + 2 * jh, 2)) << 4;
                if (BITS == 5) u |= uint2(extract_bits(high[t], 16 * jl + jh, 1), extract_bits(high[t], 16 * jl + 2 + jh, 1)) << 4;
                float2 w = gq_weights<BITS>(float2(u), s);
#pragma clang loop unroll(full)
                for (uint i = 0; i < TOKENS; i++) sum[i] = fma(w, TOKENS == 1 ? fours[c / 4][c % 4] : simd_broadcast(own[i], ushort(16 * h + c)), sum[i]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++)
#pragma clang loop unroll(full)
        for (uint n = 0; n < 2; n++) sums[(part * TOKENS + i) * 64 + 16 * q + 8 * n + g] = sum[i][n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) join<64, TOKENS>(sums, y, O, T, at.x, first, parts, l);
}

// The same by dense bf16 [O, K] of any O and K: groups (ceil(O / 32), ceil(T / TOKENS)), a lane one row. sums: P TOKENS 32 floats.
template <uint TOKENS>
kernel void few_dense(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device float* y [[buffer(3)]],
                      constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                      threadgroup float* sums [[threadgroup(0)]], uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                      uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    uint runs = K / 32, first = at.y * TOKENS, from = part * runs / parts, to = (part + 1) * runs / parts;
    device const bfloat* row = w + (ulong)min(32 * at.x + l, O - 1) * K;
    device const float* in[TOKENS];
    float sum[TOKENS];
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++) {
        in[i] = x + (ulong)min(first + i, T - 1) * K;
        sum[i] = 0.0f;
    }
    for (uint r = from; r < to; r++) {
        float own[TOKENS];
#pragma clang loop unroll(full)
        for (uint i = 0; i < TOKENS; i++) own[i] = in[i][32 * r + l];
        uint4 held[4];
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) held[c] = uint4(((device const packed_uint4*)row)[4 * r + c]);
#pragma clang loop unroll(full)
        for (uint c = 0; c < 32; c++) {
            uint two = held[c / 8][c % 8 / 2];
            float v = as_type<float>(c % 2 ? two & 0xffff0000u : two << 16);
#pragma clang loop unroll(full)
            for (uint i = 0; i < TOKENS; i++) sum[i] = fma(v, simd_broadcast(own[i], ushort(c)), sum[i]);
        }
    }
    // (columns past the last whole run: the last part's)
    if (part + 1 == parts)
        for (uint k = 32 * runs; k < K; k++)
#pragma clang loop unroll(full)
            for (uint i = 0; i < TOKENS; i++) sum[i] = fma(float(row[k]), in[i][k], sum[i]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++) sums[(part * TOKENS + i) * 32 + l] = sum[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) join<32, TOKENS>(sums, y, O, T, at.x, first, parts, l);
}

// A tile: the weights of 64 rows and 16 columns, a column after another, as f32.
constant uint TILE = 64 * 16;

// Lane l's 32 weights of step `step` (64 rows, 16 columns) of W put in the step's tile: W in a block layout of `BITS`, or (`BITS` 16) dense bf16 of K
// columns, whose rows are cut in 64s as a pack's are.
template <uint BITS> inline void fill(threadgroup float* tile, device const uchar* data, device const bfloat* scales, uint K, ulong block, uint step, uint l) {
    if (BITS == 16) {
        // (a lane the 16 columns of two rows)
#pragma clang loop unroll(full)
        for (uint h = 0; h < 2; h++) {
            device const packed_uint4* row = (device const packed_uint4*)((device const bfloat*)data + ((ulong)block * 64 + 32 * h + l) * K + 16 * step);
            uint4 two[2] = {uint4(row[0]), uint4(row[1])};
#pragma clang loop unroll(full)
            for (uint c = 0; c < 16; c++) tile[64 * c + 32 * h + l] = as_type<float>(c % 2 ? two[c / 8][c % 8 / 2] & 0xffff0000u : two[c / 8][c % 8 / 2] << 16);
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
            float4 w = gq_weights<BITS>(float4(lane.codes(half_, c / 2, c % 2)), s);
            threadgroup float* column = tile + 64 * (8 * (c / 2) + 2 * t + c % 2) + 32 * half_ + g;
            for (uint n = 0; n < 4; n++) column[8 * n] = w[n];
        }
    }
}

// 8 `EIGHTS` tokens a group by W as `fill` takes it, O a multiple of 64, K of 16; T at least 8, or fewer where x holds eight rows all the same (those past T
// are read and not written). Groups (O / 64, ceil(T / (8 EIGHTS))) of P SIMD groups, each a part of the columns with a tile of its own: none waits for another
// before the parts are added. room: P times the larger of TILE and 512 EIGHTS floats. The loops over a SIMD group's matrices are unrolled: they are its
// registers, and ones taken by a number known only as it runs are kept in memory.
template <uint BITS, uint EIGHTS>
kernel void own(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                threadgroup float* room [[threadgroup(0)]], uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    constexpr uint ROOM = 512 * EIGHTS > TILE ? 512 * EIGHTS : TILE;
    threadgroup float* tile = room + ROOM * part;
    uint runs = K / 32, first = at.y * 8 * EIGHTS, last = max(T, 8u) - 8;
    simdgroup_float8x8 sum[EIGHTS][8];
    uint in[EIGHTS];
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++) {
        // (eight tokens of which some are past the last: the last eight, those that another eight has not written again; all past it: not written)
        in[e] = min(first + 8 * e, last) * K;
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) sum[e][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint end = part + 1 == parts ? K / 16 : 2 * ((part + 1) * runs / parts);
    for (uint step = 2 * (part * runs / parts); step < end; step++) {
        fill<BITS>(tile, data, scales, K, at.x, step, l);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; i++) {
            simdgroup_float8x8 a[EIGHTS], w;
#pragma clang loop unroll(full)
            for (uint e = 0; e < EIGHTS; e++) simdgroup_load(a[e], x + (in[e] + 16 * step + 8 * i), K);
#pragma clang loop unroll(full)
            for (uint r = 0; r < 8; r++) {
                simdgroup_load(w, tile + 512 * i + 8 * r, 64);
#pragma clang loop unroll(full)
                for (uint e = 0; e < EIGHTS; e++) simdgroup_multiply_accumulate(sum[e][r], a[e], w, sum[e][r]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++)
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) simdgroup_store(sum[e][r], tile + 512 * e + 8 * r, 64);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 32 * part + l; i < 512 * EIGHTS; i += 32 * parts) {
        uint from = first + i / 512 * 8, row = min(from, last) + i % 512 / 64;
        if (row < from || row >= T) continue;
        float v = 0.0f;
        for (uint p = 0; p < parts; p++) v += room[ROOM * p + i];
        y[(ulong)row * O + 64 * at.x + i % 64] = v;
    }
}

// The most SIMD groups of a group of the products of many tokens, each with a tile of its own.
constant uint TILES = 4;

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

#define FEW(BITS, TOKENS) \
    template [[host_name("few_" #BITS "_" #TOKENS)]] kernel void few<BITS, TOKENS>( \
        device const float*, device const uchar*, device const bfloat*, device float*, constant uint&, constant uint&, constant uint&, threadgroup float*, uint3, uint, uint, uint);
#define FEW_DENSE(TOKENS) \
    template [[host_name("few_16_" #TOKENS)]] kernel void few_dense<TOKENS>( \
        device const float*, device const bfloat*, device float*, constant uint&, constant uint&, constant uint&, threadgroup float*, uint3, uint, uint, uint);
#define OWN(BITS, EIGHTS) \
    template [[host_name("own_" #BITS "_" #EIGHTS)]] kernel void own<BITS, EIGHTS>( \
        device const float*, device const uchar*, device const bfloat*, device float*, constant uint&, constant uint&, constant uint&, threadgroup float*, uint3, uint, uint, uint);
FEW(6, 1) FEW(6, 2) FEW(6, 4) FEW(5, 1) FEW(5, 2) FEW(5, 4) FEW(4, 1) FEW(4, 2) FEW(4, 4) FEW_DENSE(1) FEW_DENSE(2) FEW_DENSE(4)
OWN(6, 1) OWN(6, 2) OWN(5, 1) OWN(5, 2) OWN(4, 1) OWN(4, 2) OWN(16, 2)
