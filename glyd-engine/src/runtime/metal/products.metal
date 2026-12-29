// The products a step's time is spent in, made for speed: kernels.metal's and formats.metal's products are the plain ones beside them, for every layout and
// any number of tokens. One kernel for a kind of layout, whatever the model: the sizes are arguments, the variants templates over the codes' bits (16: dense
// bf16) and the tokens at once.
//
// The tokens of a step that writes (`few`, `own`) have one order of adding, so that a token's product has the same bits whatever runs beside it: a row's
// columns are cut in P parts (whole runs of 32, R of them: part p from run p R / P to run (p + 1) R / P, rounded down; columns past the last whole run are
// the last part's); a part's sum is one chain of fused multiply-adds from zero, column after column; the parts' sums are added in order, to zero. P is the
// matrix's alone (`parts_of`, gpu.rs). A product of 8 x 8 matrices added to a sum is that chain too.
//
// `few` and `own`: a weight is read once, decoded in registers and multiplied there, for up to 4 tokens a value at a time, for 8 or 16 in 8 x 8 matrices.
// `many` (a prompt's chunk): SIMD groups that decode into tiles for one another, so that a tile serves up to 128 tokens, in one chain. `turns`: the same chain
// in less time, for the matrices whose weights a 16-bit float holds.
#include <metal_stdlib>
using namespace metal;

// The words of one step that lane l holds, of a block layout of `BITS` (six, five or four): the low four bits of its 32 codes in two pairs of words (rows
// 8n + g for n 0-3, then 4-7), the high bits, where the layout has them, before those. In half-words: the first of a word is the weights of jl = 0.
template <uint BITS> inline ushort4 gq_codes(ushort4 low, ushort2 high, uint half_, uint jh, uint jl) {
    ushort4 word = ushort4(low[jl], low[jl], low[2 + jl], low[2 + jl]);
    ushort4 u = (word >> (ushort4(0, 8, 0, 8) + ushort(4 * jh))) & 15;
    if (BITS == 6) u |= ((ushort4(high[jl]) >> (ushort4(0, 4, 8, 12) + ushort(2 * jh))) & 3) << 4;
    if (BITS == 5) u |= ((ushort4(high[jl]) >> (ushort4(0, 2, 4, 6) + ushort(8 * half_ + jh))) & 1) << 4;
    return u;
}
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
    ushort4 codes(uint half_, uint jh, uint jl) const { return gq_codes<BITS>(low[half_], high[half_], half_, jh, jl); }
};

// The half `odd` of those words by itself.
template <uint BITS> struct GqHalf {
    ushort4 low;
    ushort2 high;

    GqHalf(device const uchar* step, uint odd, uint l) {
        low = ((device const ushort4*)(step + 128 * (BITS - 4)))[32 * odd + l];
        high = BITS > 4 ? ((device const ushort2*)step)[(BITS > 5 ? 32 * odd : 0) + l] : 0;
    }
    ushort4 at(uint odd, uint jh, uint jl) const { return gq_codes<BITS>(low, high, odd, jh, jl); }
};

// The weights of `codes` whose scales are s: the bf16 nearest to (code - 2^(BITS - 1)) s, ties to even, as formats.metal's `gq_round`. By a product and a
// fused step, which take a fraction of the time of a float made a bfloat: with w = code - 2^(BITS - 1), w s has 14 bits at most and 65537 s has 24, so
// w (65537 s) = 65536 w s + w s is rounded once, at the last bit a bf16 keeps of w s (a tie goes to the even one: 65536 w s has no bit there), and taking
// 65536 w s off again is exact. So for every scale from 2^-97 to 2^103.
template <typename V> inline V gq_rounded(V w, V s) { return fma(w, s * -65536.0f, w * (s * 65537.0f)); }
// Of codes as they are read: one is made a number by its bits, a half of 1024 + code less 1024 and the offset (exact), in less time than a conversion takes.
template <uint BITS> inline float2 gq_weights(ushort2 codes, float2 s) {
    return gq_rounded(float2(as_type<half2>(ushort2(codes | 0x6400)) - half(1024 + (1u << (BITS - 1)))), s);
}
template <uint BITS> inline float4 gq_weights(ushort4 codes, float4 s) {
    return gq_rounded(float4(as_type<half4>(ushort4(codes | 0x6400)) - half(1024 + (1u << (BITS - 1)))), s);
}

// The tokens of a group: where each one's input row begins, and where its products by the group's rows go. (A group of fewer tokens than it takes runs its
// last again, and writes it once: `join`'s n.)
template <uint TOKENS> struct Rows {
    device const float* in[TOKENS];
    device float* out[TOKENS];
};

// The parts' sums of a group's rows (`high` of the HIGH a token, the first n of TOKENS tokens a part) added in order and written: each lane of one SIMD
// group its rows.
template <uint HIGH, uint TOKENS> inline void join(threadgroup const float* sums, Rows<TOKENS> rows, uint n, uint high, uint parts, uint l) {
    for (uint i = 0; i < min(TOKENS, n); i++)
        for (uint o = l; o < high; o += 32) {
            float v = 0.0f;
            for (uint p = 0; p < parts; p++) v += sums[(p * TOKENS + i) * HIGH + o];
            rows.out[i][o] = v;
        }
}

// The first n of up to `TOKENS` tokens by 64 rows (row block `block`) of a block layout of `BITS` and K columns, in a group of P SIMD groups, each a part
// of the columns; a lane has two rows and all their columns. sums: P TOKENS 64 floats.
template <uint BITS, uint TOKENS>
inline void few_block(Rows<TOKENS> rows, uint n, device const uchar* data, device const bfloat* scales, uint K, ulong block, threadgroup float* sums, uint l,
                      uint part, uint parts) {
    // (the lane's rows: 8 n + g for the two n of its pair in its half of the block)
    uint g = l / 4, q = l % 4, half_ = q / 2, pair = q % 2, runs = K / 32, from = part * runs / parts, to = (part + 1) * runs / parts;
    ulong start = block * runs + from;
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
        in[i] = rows.in[i] + 32 * from + (TOKENS == 1 ? 4 * q : l);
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
                float2 w = gq_weights<BITS>(ushort2(u), s);
#pragma clang loop unroll(full)
                for (uint i = 0; i < TOKENS; i++) sum[i] = fma(w, TOKENS == 1 ? fours[c / 4][c % 4] : simd_broadcast(own[i], ushort(16 * h + c)), sum[i]);
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++)
#pragma clang loop unroll(full)
        for (uint two = 0; two < 2; two++) sums[(part * TOKENS + i) * 64 + 16 * q + 8 * two + g] = sum[i][two];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) join<64, TOKENS>(sums, rows, n, 64, parts, l);
}

// The rows of the tokens `first` to `first + TOKENS` of T, one after another in x [T, K] and in y [T, O], the products from row `at` of each.
template <uint TOKENS> inline Rows<TOKENS> close(device const float* x, device float* y, uint K, uint O, uint T, uint first, uint at) {
    Rows<TOKENS> rows;
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++) {
        ulong t = min(first + i, T - 1);
        rows.in[i] = x + t * K;
        rows.out[i] = y + t * O + at;
    }
    return rows;
}

// Up to `TOKENS` tokens a group by a block layout of `BITS` [O, K]. Groups (O / 64, ceil(T / TOKENS)) as `few_block`'s.
template <uint BITS, uint TOKENS>
kernel void few(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                threadgroup float* sums [[threadgroup(0)]], uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    uint first = at.y * TOKENS;
    few_block<BITS, TOKENS>(close<TOKENS>(x, y, K, O, T, first, 64 * at.x), T - first, data, scales, K, at.x, sums, l, part, parts);
}

// The same by dense bf16 of any K: `high` rows, 32 at most, a lane one (`row`, its K weights). sums: P TOKENS 32 floats.
template <uint TOKENS>
inline void few_dense_block(Rows<TOKENS> rows, uint n, device const bfloat* row, uint K, uint high, threadgroup float* sums, uint l, uint part, uint parts) {
    uint runs = K / 32, from = part * runs / parts, to = (part + 1) * runs / parts;
    float sum[TOKENS];
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++) sum[i] = 0.0f;
    for (uint r = from; r < to; r++) {
        float own[TOKENS];
#pragma clang loop unroll(full)
        for (uint i = 0; i < TOKENS; i++) own[i] = rows.in[i][32 * r + l];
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
            for (uint i = 0; i < TOKENS; i++) sum[i] = fma(float(row[k]), rows.in[i][k], sum[i]);
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++) sums[(part * TOKENS + i) * 32 + l] = sum[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) join<32, TOKENS>(sums, rows, n, high, parts, l);
}

// Up to `TOKENS` tokens a group by dense bf16 [O, K] of any O and K: groups (ceil(O / 32), ceil(T / TOKENS)) as `few_dense_block`'s.
template <uint TOKENS>
kernel void few_dense(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device float* y [[buffer(3)]],
                      constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                      threadgroup float* sums [[threadgroup(0)]], uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                      uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    uint first = at.y * TOKENS;
    few_dense_block<TOKENS>(close<TOKENS>(x, y, K, O, T, first, 32 * at.x), T - first, w + (ulong)min(32 * at.x + l, O - 1) * K, K, min(32u, O - 32 * at.x),
                            sums, l, part, parts);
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
            float4 w = gq_weights<BITS>(lane.codes(half_, c / 2, c % 2), s);
            threadgroup float* column = tile + 64 * (8 * (c / 2) + 2 * t + c % 2) + 32 * half_ + g;
            for (uint n = 0; n < 4; n++) column[8 * n] = w[n];
        }
    }
}

// The products of 5 to 48 tokens have two forms of the same bits, of which gpu.rs compiles one (`GLYD_REGISTERS`): matrices made in the registers, and matrices
// loaded from a tile, for a GPU or a compiler on which the first does not build or does otherwise than `places` holds it to.
#if GLYD_REGISTERS

// The place of lane l's two values in the registers of an 8 x 8 matrix (`thread_elements`): their row, and the first of their two columns. `places` says what a
// GPU does, and the engine takes none that does otherwise (gpu.rs, `open`).
inline uint2 place(uint l) { return uint2(4 * (l / 16) + l / 2 % 4, 4 * (l / 8 % 2) + 2 * (l % 2)); }
kernel void places(device uint* wrong [[buffer(0)]], uint l [[thread_index_in_simdgroup]]) {
    threadgroup float value[64];
    value[2 * l] = 2 * l;
    value[2 * l + 1] = 2 * l + 1;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 m;
    simdgroup_load(m, value, 8);
    float first = 8 * place(l).x + place(l).y;
    wrong[l] = m.thread_elements()[0] != first || m.thread_elements()[1] != first + 1;
}

// The first n of 8 `EIGHTS` tokens by 64 rows (row block `block`) of W in a block layout of `BITS` and K columns, or (`BITS` 16) dense bf16 cut in 64s of rows
// as a pack is, K a multiple of 16, in a group of P SIMD groups, each a part of the columns. y^T = W x^T by 8 x 8 matrices that are made in the registers: a lane
// has two columns of one row of each, as the block layouts keep them (lane 4 g + t: row g, columns 2 t and 2 t + 1), so it reads the words of the lane whose
// place it has, and no weight goes through threadgroup memory, where the products would wait for the weights to be written and the next weights for the products.
// Every loop over matrices is unrolled: they are a SIMD group's registers, and ones taken by a number known only as it runs are kept in memory.
// sums: P times 512 EIGHTS floats.
template <uint BITS, uint EIGHTS>
inline void own_block(Rows<8 * EIGHTS> rows, uint n, device const uchar* data, device const bfloat* scales, uint K, ulong block, threadgroup float* sums, uint l,
                      uint part, uint parts) {
    uint row = place(l).x, column = place(l).y, runs = K / 32;
    simdgroup_float8x8 sum[EIGHTS][8];
    device const float* in[EIGHTS][2];
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++) {
#pragma clang loop unroll(full)
        for (uint two = 0; two < 2; two++) in[e][two] = rows.in[8 * e + column + two] + row;
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) sum[e][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    device const bfloat* dense = (device const bfloat*)data + (block * 64 + row) * K + column;
    uint end = part + 1 == parts ? K / 16 : 2 * ((part + 1) * runs / parts);
    for (uint step = 2 * (part * runs / parts); step < end; step++) {
        ulong at = BITS == 16 ? 0 : block * (K / 16) + step;
        device const packed_bfloat4* scale = (device const packed_bfloat4*)(scales + (at / 2) * 64 + 8 * row);
        GqLane<BITS == 16 ? 4 : BITS> lane(data + at * (128 * BITS), 4 * row + column / 2);
#pragma clang loop unroll(full)
        for (uint jh = 0; jh < 2; jh++) {
            simdgroup_float8x8 a[EIGHTS];
#pragma clang loop unroll(full)
            for (uint e = 0; e < EIGHTS; e++)
#pragma clang loop unroll(full)
                for (uint two = 0; two < 2; two++) a[e].thread_elements()[two] = in[e][two][16 * step + 8 * jh];
#pragma clang loop unroll(full)
            for (uint half_ = 0; half_ < 2; half_++) {
                float4 w[2];
#pragma clang loop unroll(full)
                for (uint two = 0; two < 2; two++) {
                    if (BITS != 16) w[two] = gq_weights<BITS == 16 ? 4 : BITS>(lane.codes(half_, jh, two), float4(bfloat4(scale[half_])));
                    else
#pragma clang loop unroll(full)
                        for (uint q = 0; q < 4; q++) w[two][q] = float(dense[8 * (4 * half_ + q) * K + 16 * step + 8 * jh + two]);
                }
#pragma clang loop unroll(full)
                for (uint q = 0; q < 4; q++) {
                    simdgroup_float8x8 v;
                    v.thread_elements()[0] = w[0][q];
                    v.thread_elements()[1] = w[1][q];
#pragma clang loop unroll(full)
                    for (uint e = 0; e < EIGHTS; e++) simdgroup_multiply_accumulate(sum[e][4 * half_ + q], v, a[e], sum[e][4 * half_ + q]);
                }
            }
        }
    }
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++)
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++)
#pragma clang loop unroll(full)
            for (uint two = 0; two < 2; two++) sums[(part * EIGHTS + e) * 512 + 64 * (column + two) + 8 * r + row] = sum[e][r].thread_elements()[two];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 32 * part + l; i < 64 * min(n, 8 * EIGHTS); i += 32 * parts) {
        float v = 0.0f;
        for (uint p = 0; p < parts; p++) v += sums[512 * EIGHTS * p + i];
        rows.out[i / 64][i % 64] = v;
    }
}

// 8 `EIGHTS` tokens a group by W [O, K] as `own_block` takes it, O a multiple of 64. Groups (O / 64, ceil(T / (8 EIGHTS))) as `own_block`'s.
template <uint BITS, uint EIGHTS>
kernel void own(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                threadgroup float* sums [[threadgroup(0)]], uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    uint first = at.y * 8 * EIGHTS;
    own_block<BITS, EIGHTS>(close<8 * EIGHTS>(x, y, K, O, T, first, 64 * at.x), T - first, data, scales, K, at.x, sums, l, part, parts);
}

#else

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

// `own` for the first n of 8 `EIGHTS` tokens whose rows are anywhere: a SIMD group brings the 16 columns of a step to its tile's side, a lane four values of
// one row of each eight (`mine`, moved to the lane's columns). room: P times OWN_APART floats.
constant uint OWN_APART = TILE + 256;
// What the values brought from a buffer wait for before they are loaded: both kinds of memory. On an Apple M2 (macOS 26) the wait for threadgroup memory alone
// let a SIMD group load places that the plain copy had not reached yet, in some runs and not in others.
constant mem_flags COPIED = mem_flags::mem_device | mem_flags::mem_threadgroup;
template <uint BITS, uint EIGHTS>
inline void own_block(Rows<8 * EIGHTS> rows, uint n, device const uchar* data, device const bfloat* scales, uint K, ulong block, threadgroup float* room,
                      uint l, uint part, uint parts) {
    threadgroup float* tile = room + OWN_APART * part;
    threadgroup float* near = tile + TILE;
    uint runs = K / 32;
    simdgroup_float8x8 sum[EIGHTS][8];
    device const float* mine[EIGHTS];
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++) {
        mine[e] = rows.in[8 * e + l / 4] + 4 * (l % 4);
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8; r++) sum[e][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    uint end = part + 1 == parts ? K / 16 : 2 * ((part + 1) * runs / parts);
    for (uint step = 2 * (part * runs / parts); step < end; step++) {
        fill<BITS>(tile, data, scales, K, block, step, l);
#pragma clang loop unroll(full)
        for (uint e = 0; e < EIGHTS; e++) ((threadgroup packed_float4*)(near + 128 * e))[l] = *(device const packed_float4*)(mine[e] + 16 * step);
        simdgroup_barrier(COPIED);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 2; i++) {
            simdgroup_float8x8 a[EIGHTS], w;
#pragma clang loop unroll(full)
            for (uint e = 0; e < EIGHTS; e++) simdgroup_load(a[e], near + 128 * e + 8 * i, 16);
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
    for (uint i = 32 * part + l; i < 64 * min(n, 8 * EIGHTS); i += 32 * parts) {
        float v = 0.0f;
        for (uint p = 0; p < parts; p++) v += room[OWN_APART * p + i];
        rows.out[i / 64][i % 64] = v;
    }
}

#endif

// The rows of the first n of up to `TOKENS` pairs of `list`: pair j reads row j / topk of x [., K] and writes row j of y [., O], from its row `at`.
template <uint TOKENS>
inline Rows<TOKENS> apart(device const float* x, device float* y, device const uint* list, uint K, uint O, uint topk, uint n, uint at) {
    Rows<TOKENS> rows;
#pragma clang loop unroll(full)
    for (uint i = 0; i < TOKENS; i++) {
        uint j = list[min(i, n - 1)];
        rows.in[i] = x + (ulong)(j / topk) * K;
        rows.out[i] = y + (ulong)j * O + at;
    }
    return rows;
}

// The first n of up to `TOKENS` pairs of `list` (`apart`) by 64 rows, from row `out`, of the matrix [O, K] at row `at` of a stack of them.
template <uint BITS, uint TOKENS>
inline void few_apart(device const float* x, device float* y, device const uint* list, uint n, device const uchar* data, device const bfloat* scales, uint K,
                      uint O, uint topk, ulong at, uint out, threadgroup float* sums, uint l, uint part, uint parts) {
    if (BITS != 16) {
        few_block<BITS, TOKENS>(apart<TOKENS>(x, y, list, K, O, topk, n, out), n, data, scales, K, (at + out) / 64, sums, l, part, parts);
        return;
    }
    // (a lane has one row of a dense stack: 32 of the 64, then the others)
#pragma clang loop unroll(full)
    for (uint o = out; o < out + 64; o += 32) {
        few_dense_block<TOKENS>(apart<TOKENS>(x, y, list, K, O, topk, n, o), n, (device const bfloat*)data + (at + o + l) * K, K, 32, sums, l, part, parts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The experts' products: E matrices [O, K] end to end, in a block layout of `BITS` or (16) dense bf16, O a multiple of 64, K of 16; pair j the row j / topk
// of x by its expert's, its products in row j of y, zeros where its expert is past the last. The pairs that chose one expert go together, by the plan that
// `moe_plan` makes: groups (O / 64, runs), each a run's at most 16 pairs. runs [., 3]: a run's expert, its first place in `list` and its pairs (none: a run
// left over); list: the pairs, those of one expert together. A run goes by the kernel its number of pairs takes, as `cut` (gpu.rs) has it for the products of
// every token, in their order of adding, the parts by the launch's. `FEW_PAIRS`: the runs of up to four pairs, room P times 256 floats; else those of more, room P
// times 1,024 (one kernel for both would hold the memory and the registers of the larger for the smaller, and a core would run fewer groups at once).
template <uint BITS, bool FEW_PAIRS>
kernel void experts(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                    device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& topk [[buffer(6)]],
                    constant uint& E [[buffer(7)]], device const uint* list [[buffer(8)]], device const packed_uint3* runs [[buffer(9)]],
                    threadgroup float* room [[threadgroup(0)]], uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]],
                    uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    uint3 run = uint3(runs[at.y]);
    uint e = run.x, n = run.z, out = 64 * at.x;
    device const uint* pairs = list + run.y;
    if (n == 0 || (n <= 4) != FEW_PAIRS) return;
    if (e >= E) {
        for (uint i = 0; part == 0 && i < n; i++)
            for (uint o = l; o < 64; o += 32) y[(ulong)pairs[i] * O + out + o] = 0.0f;
        return;
    }
    ulong row = (ulong)e * O, block = (row + out) / 64;
    if (!FEW_PAIRS && n > 8)
        own_block<BITS, 2>(apart<16>(x, y, pairs, K, O, topk, n, out), n, data, scales, K, block, room, l, part, parts);
    else if (!FEW_PAIRS)
        own_block<BITS, 1>(apart<8>(x, y, pairs, K, O, topk, n, out), n, data, scales, K, block, room, l, part, parts);
    else if (n > 2)
        few_apart<BITS, 4>(x, y, pairs, n, data, scales, K, O, topk, row, out, room, l, part, parts);
    else if (n == 2)
        few_apart<BITS, 2>(x, y, pairs, n, data, scales, K, O, topk, row, out, room, l, part, parts);
    else
        few_apart<BITS, 1>(x, y, pairs, n, data, scales, K, O, topk, row, out, room, l, part, parts);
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

#if GLYD_REGISTERS

// How many times its value a weight is in a tile of `turns`: with it a bf16 from 2^-26 to 16 is a normal 16-bit float, exactly. (A sum of such products is that
// many times the sum of the plain ones, to the bit, unless one on the way lies below 2^-126 or above 2^115.)
constant float HELD = 4096;

// `many` for a block layout whose weights `in_halves` (quant.rs) has held to those bounds: the same bits. Groups (O / 64, T / N) of 4 SIMD groups, for N = 64 / H
// tokens (H 1 or 2), T a multiple of N, K of 32: a SIMD group multiplies an H-th of the 64 rows by 16 tokens.
//
// The arrangement is that of kernel_mul_mm of llama.cpp (ggml/src/ggml-metal/kernels/mul_mm.metal; MIT License, Copyright (c) 2023-2026 The ggml authors): the
// SIMD groups unpack a tile of 64 rows and 32 columns for one another, each lane 16 weights, which it reads before the turn's first barrier and puts by in
// blocks of 8 x 8 values side by side. Changed here: the layout of the codes, the weights put by as 16-bit floats of `HELD` times their value, the activations
// read into the registers (`place`) instead of put by as well, 64 or 32 tokens a group.
template <uint BITS, uint H>
kernel void turns(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const bfloat* scales [[buffer(2)]],
                  device float* y [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& T [[buffer(6)]],
                  uint3 at [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]], uint me [[simdgroup_index_in_threadgroup]]) {
    constexpr uint R = 8 / H, N = 64 / H;
    threadgroup half tile[64 * 32];
    // (the SIMD group's first eight rows of the 64, its first token)
    uint high = R * (me % H), first = at.y * N + 16 * (me / H);
    if (first + 16 > T) return;
    simdgroup_float8x8 sum[2][R];
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2; e++)
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) sum[e][r] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint2 p = place(l);
    for (uint k = 0; k < K; k += 32) {
        // (the lane's words: of the turn's first or second 16 columns, half of the 64 rows)
        ulong step = (ulong)at.x * (K / 16) + k / 16 + me / 2;
        uint odd = me % 2, g = l / 4, t = l % 4;
        GqHalf<BITS> codes(data + step * (128 * BITS), odd, l);
        float4 s = float4(bfloat4(((device const packed_bfloat4*)(scales + (step / 2) * 64 + 8 * g))[odd])) * HELD, w[4];
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) w[c] = gq_weights<BITS>(codes.at(odd, c / 2, c % 2), s);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // (a block a column after another: rows 32 `odd` + 8n + g of columns 16 (me / 2) + 8 (c / 2) + 2t + c % 2)
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) {
            threadgroup half* to = tile + 64 * (8 * (2 * (me / 2) + c / 2) + 4 * odd) + 8 * (2 * t + c % 2) + g;
#pragma clang loop unroll(full)
            for (uint n = 0; n < 4; n++) to[64 * n] = half(w[c][n]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint c = 0; c < 4; c++) {
            simdgroup_half8x8 b[R];
            simdgroup_float8x8 a[2];
#pragma clang loop unroll(full)
            for (uint r = 0; r < R; r++) simdgroup_load(b[r], tile + 64 * (8 * c + high + r), 8);
#pragma clang loop unroll(full)
            for (uint e = 0; e < 2; e++) {
                float2 own = float2(*(device const packed_float2*)(x + (ulong)(first + 8 * e + p.x) * K + k + 8 * c + p.y));
                a[e].thread_elements()[0] = own.x;
                a[e].thread_elements()[1] = own.y;
            }
#pragma clang loop unroll(full)
            for (uint r = 0; r < R; r++)
#pragma clang loop unroll(full)
                for (uint e = 0; e < 2; e++) simdgroup_multiply_accumulate(sum[e][r], a[e], b[r], sum[e][r]);
        }
    }
#pragma clang loop unroll(full)
    for (uint e = 0; e < 2; e++)
#pragma clang loop unroll(full)
        for (uint r = 0; r < R; r++) {
            sum[e][r].thread_elements()[0] *= 1 / HELD;
            sum[e][r].thread_elements()[1] *= 1 / HELD;
            simdgroup_store(sum[e][r], y + (ulong)(first + 8 * e) * O + 64 * at.x + 8 * (high + r), O);
        }
}
#define TURNS(BITS, H, TOKENS) \
    template [[host_name("turns_" #BITS "_" #TOKENS)]] kernel void turns<BITS, H>( \
        device const float*, device const uchar*, device const bfloat*, device float*, constant uint&, constant uint&, constant uint&, uint3, uint, uint);
TURNS(6, 1, 64) TURNS(6, 2, 32) TURNS(5, 1, 64) TURNS(5, 2, 32) TURNS(4, 1, 64) TURNS(4, 2, 32)

#endif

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
OWN(6, 1) OWN(6, 2) OWN(5, 1) OWN(5, 2) OWN(4, 1) OWN(4, 2) OWN(16, 1) OWN(16, 2)

#define EXPERTS(BITS, NAME, FEW_PAIRS) \
    template [[host_name("experts_" #BITS "_" NAME)]] kernel void experts<BITS, FEW_PAIRS>( \
        device const float*, device const uchar*, device const bfloat*, device float*, constant uint&, constant uint&, constant uint&, constant uint&, \
        device const uint*, device const packed_uint3*, threadgroup float*, uint3, uint, uint, uint);
EXPERTS(16, "4", true) EXPERTS(6, "4", true) EXPERTS(5, "4", true) EXPERTS(4, "4", true)
EXPERTS(16, "16", false) EXPERTS(6, "16", false) EXPERTS(5, "16", false) EXPERTS(4, "16", false)
