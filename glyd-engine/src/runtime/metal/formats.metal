// Glyd's own weight formats as Metal kernels (#187), compiled with kernels.metal when the GPU is opened (gpu.rs). Written from the formats' own
// descriptions (glyd-gpu/src/pack.rs) and held to its CPU decoders: every weight a kernel decodes is the bf16 the CPU's unpack gives, bit for bit.
//
// Every format is laid out in steps of 64 rows by 16 columns, a step's 1024 weights in the order of the tensor cores' operand: lane l = 4g + t holds
// weight i = 4n + 2jh + jl at row 8n + g and column 8jh + 2t + jl of its step. A kernel here decodes one step at a time into a tile in threadgroup
// memory (each lane its own 32 weights), then multiplies the tile by the activations. Correct first: nothing is tuned.
//
// Bounds: a Metal kernel checks no index, and a pack is read from a model file. The host holds every buffer to the numbers these loops use before it
// launches one (quant.rs: the buffers' sizes against the shape, a tiered pack's blocks against its digits, a 12-bit pack's exception runs against its
// list), and the kernels read a pack's variable-length parts (a tiered step's block, a 12-bit step's exceptions) only below the lengths the host gives.
#include <metal_stdlib>
using namespace metal;

// A bf16 word as f32 (exact).
inline float gq_bf(uint h) { return as_type<float>(h << 16); }

// f32 rounded to bf16, to nearest and ties to even, as glyd-gpu's f32_bf16 (its integer arithmetic, so the same bits for every input).
inline uint gq_round(float x) {
    uint b = as_type<uint>(x);
    return (b + 0x7FFFu + ((b >> 16) & 1u)) >> 16;
}

// Lane l's weight i: its row (bits 0-7) and column (bits 8-15) within its step.
inline uint2 gq_place(uint l, uint i) {
    uint g = l / 4, t = l % 4, n = i / 4, j = i % 4;
    return uint2(8 * n + g, 8 * (j >> 1) + 2 * t + (j & 1));
}

// The scale of lane l's weight i in a block layout's step `step`: 64 scales (bf16 or an exact four-bit pack's word) a pair of steps, at 8g + n.
inline uint gq_scale(device const ushort* blocks, ulong step, uint l, uint i) {
    return blocks[(step / 2) * 64 + 8 * (l / 4) + i / 4];
}

// The four-, five- and six-bit block layouts' code of lane l's weight i (pack.rs's unpack_int4, unpack_int5, unpack_int6): the high bits where the
// layout has them (two of six, one of five), then the low four. w: the step's words.
inline uint gq_code(uint bits, device const uint* w, uint l, uint i) {
    uint pr = i / 2, h = i % 2;
    if (bits == 3) {
        // (pack.rs's unpack_int3: the high bit as the five-bit layout's, the low two as the six-bit layout's high two, after 128 bytes)
        uint hi = w[l], lo = w[32 + 32 * (pr / 8) + l];
        return ((hi >> (pr + 16 * h)) & 1u) << 2 | ((lo >> (2 * (pr % 8) + 16 * h)) & 3u);
    }
    uint lo_at = bits == 6 ? 64 : (bits == 5 ? 32 : 0);
    uint q = pr / 4;
    uint lo = w[lo_at + 2 * (l + 32 * (q / 2)) + (q % 2)];
    uint u = (lo >> (4 * (pr % 4) + 16 * h)) & 15u;
    if (bits == 6) {
        uint hi = w[32 * (pr / 8) + l];
        u |= ((hi >> (2 * (pr % 8) + 16 * h)) & 3u) << 4;
    } else if (bits == 5) {
        uint hi = w[l];
        u |= ((hi >> (pr + 16 * h)) & 1u) << 4;
    }
    return u;
}

// An exact four-bit pack's scale word as f32 (pack.rs's int4h_scale): bit 15 the sign, bits 11-14 the exponent over `base`, bits 0-10 the fraction's top 11.
inline float gq_int4h_scale(uint h, uint base) {
    return as_type<float>(((h & 0x8000u) << 16) | ((((h >> 11) & 15u) + base) << 23) | ((h & 0x7FFu) << 12));
}

// The formats a kernel takes (`fmt`): the block layouts by their bits, the exact four-bit layout, and penguin's two lossless layouts.
constant uint GQ_INT6 = 6, GQ_INT5 = 5, GQ_INT4 = 4, GQ_INT3 = 3, GQ_INT4H = 13, GQ_TIERED = 2, GQ_COMPACT = 14, GQ_TWELVE = 12;

// A pack's buffers and words as a kernel reads them. data: the steps' bytes; aux: a block layout's scales, a tiered pack's blocks, a 12-bit pack's
// exceptions; base: a tiered pack's block starts, a 12-bit pack's exception runs ([steps + 1]); aux_len: aux's bytes; w0-w3: the tiers (tiered),
// the base hb (12-bit), the scales' base exponent (exact four-bit).
struct GqPack {
    device const uchar* data;
    device const uchar* aux;
    device const int* base;
    uint aux_len;
    uint w0, w1, w2;
};

// Bits [at, at + 18) of a tiered block's list, low bits first; bytes at `end` and past read as 0 (pack.rs's bits over the list's bytes alone).
inline uint gq_bits18(device const uchar* b, uint at, uint end) {
    uint v = 0;
    for (uint i = 0; i < 4; i++) {
        uint k = at / 8 + i;
        v |= (k < end ? uint(b[k]) : 0u) << (8 * i);
    }
    return (v >> (at % 8)) & 0x3FFFFu;
}

// Lane l's 32 weights of step `step` (pack.rs's tiered_unstep, its general decode for every step): the exponents of tier 1 from the lane's two digit
// words, the escapes' tier-2 digits from the words at the block's end, the tier-3 digits from its start, then the list's literals; the sign and
// mantissa from the step's bytes. Every lane of the SIMD group calls it (the escapes are counted across them). The block is read only inside
// [start, end), held below aux_len, and a block too short for its digits decodes its escapes as tier 1's escape symbol's neighbours do not exist: the
// host refuses such a pack before any launch, so this path only keeps reads in bounds.
// The sign-and-mantissa byte q (0-1023) of a step: as stored (the tiered layout), or from its nibble (the compact layout, pack.rs's expand_compact: two a
// byte, the even one low, a nibble n standing for the byte ((n & 14) << 4) | (n & 1)).
inline uint gq_sm(GqPack p, ulong step, bool compact, uint q) {
    if (!compact) return p.data[step * 1280 + 256 + q];
    uint nib = p.data[step * 768 + 256 + q / 2];
    uint n = (q % 2 == 0 ? nib : nib >> 4) & 15u;
    return ((n & 14u) << 4) | (n & 1u);
}

inline void gq_tiered(GqPack p, ulong step, uint l, bool compact, thread uint* out) {
    device const uint* dw = (device const uint*)(p.data + step * (compact ? 768 : 1280));
    uchar sym[10];
    for (uint r = 0; r < 9; r++) sym[r] = uchar(((r / 3 == 0 ? p.w0 : (r / 3 == 1 ? p.w1 : p.w2)) >> (8 * (r % 3))) & 0xFFu);
    sym[9] = uchar(p.w2 >> 24);
    uchar first[4] = {sym[0], sym[1], sym[2], 0};
    uchar e[32];
    uchar esc[32];
    uint c = 0;
    for (uint h = 0; h < 2; h++) {
        uint word = dw[32 * h + l];
        for (uint j = 0; j < 16; j++) e[16 * h + j] = first[(word >> (2 * j)) & 3u];
        uint m = word & (word >> 1) & 0x55555555u;
        while (m != 0) {
            esc[c++] = uchar(16 * h + ctz(m) / 2);
            m &= m - 1;
        }
    }
    uint k0 = simd_prefix_exclusive_sum(c);
    uint n1 = simd_sum(c);
    uint s0 = uint(p.base[step] & 0x7FFFFFFF), s1 = uint(p.base[step + 1] & 0x7FFFFFFF);
    s1 = min(s1, p.aux_len);
    s0 = min(s0, s1);
    device const uchar* b = p.aux + s0;
    uint size = s1 - s0;
    uint words = 4 * ((n1 + 15) / 16);
    bool ok = words <= size;
    // tier 2: each escape's digit; count the lane's tier-2 escapes (digit 3) for tier 3's places
    uchar d2[32];
    uint t2 = 0;
    for (uint q = 0; q < c; q++) {
        uint k = k0 + q;
        uint at = size - 4 * ((k >> 4) + 1) + ((k & 15) >> 2);
        d2[q] = ok ? uchar((b[at] >> (2 * (k & 3))) & 3u) : 0;
        if (d2[q] < 3) e[esc[q]] = sym[3 + d2[q]];
        else t2++;
    }
    uint j0 = simd_prefix_exclusive_sum(t2);
    uint T2 = simd_sum(t2);
    uint r0 = (2 * T2 + 7) >> 3;
    ok = ok && size - words >= r0;
    uint list = ok ? size - words - r0 : 0;
    uint j = j0;
    for (uint q = 0; q < c; q++) {
        if (d2[q] == 3) {
            e[esc[q]] = ok && (j >> 2) < size ? sym[6 + ((b[j >> 2] >> (2 * (j & 3))) & 3u)] : 0;
            j++;
        }
    }
    uint nl = 8 * list / 18;
    for (uint x = 0; x < nl; x++) {
        uint v = gq_bits18(b, 8 * r0 + 18 * x, r0 + list);
        uint k = v & 0x3FFu;
        if (k >= k0 && k < k0 + c) e[esc[k - k0]] = uchar(v >> 10);
    }
    for (uint i = 0; i < 32; i++) {
        uint half_ = i / 16, at = 512 * half_ + 16 * l;
        uint byte = gq_sm(p, step, compact, at + i % 16), pair = gq_sm(p, step, compact, at + (i ^ 1) % 16);
        out[i] = ((pair & 1u) << 15) | (uint(e[i]) << 7) | (byte >> 1);
    }
}

// Lane l's 32 weights of a 12-bit step (pack.rs's twelve_unstep): the high byte its sign and hb + its offset, an exception's XORed with its entry's
// byte; the low byte as stored. The step's exceptions are read only inside [exc_base[step], exc_base[step + 1]) held below aux_len / 4.
inline void gq_twelve(GqPack p, ulong step, uint l, thread uint* out) {
    device const uint* dw = (device const uint*)(p.data + step * 1536);
    uint hb = p.w0 & 0xFFu;
    uint high[32];
    for (uint q = 0; q < 4; q++) {
        uint word = dw[4 * l + q];
        for (uint j = 0; j < 4; j++) {
            uint b = (word >> (8 * j)) & 0xFFu, rot = (word >> (8 * ((j + 3) % 4) + 4)) & 0xFFu;
            high[8 * q + j] = (b & 0x80u) | ((hb + (b & 7u)) & 0xFFu);
            high[8 * q + 4 + j] = ((b & 8u) << 4) | ((hb + (rot & 7u)) & 0xFFu);
        }
    }
    device const int* exc = (device const int*)p.aux;
    uint n = p.aux_len / 4;
    uint a = min(uint(max(p.base[step], 0)), n), z = min(uint(max(p.base[step + 1], 0)), n);
    for (uint x = a; x < z; x++) {
        uint v = uint(exc[x]), at = v & 1023u;
        if (at / 32 == l) high[at % 32] ^= (v >> 16) & 0xFFu;
    }
    device const uchar* low = p.data + step * 1536 + 512;
    for (uint i = 0; i < 32; i++) out[i] = (high[i] << 8) | uint(low[(i / 16) * 512 + 16 * l + i % 16]);
}

// Lane l's weight i (its bf16 word) of step `step` of a pack in a block layout.
inline uint gq_weight(uint fmt, GqPack p, ulong step, uint l, uint i) {
    uint bits = fmt == GQ_INT6 ? 6 : (fmt == GQ_INT5 ? 5 : (fmt == GQ_INT3 ? 3 : 4));
    uint sb = bits == 6 ? 768 : (bits == 5 ? 640 : (bits == 3 ? 384 : 512));
    uint u = gq_code(bits, (device const uint*)(p.data + step * sb), l, i), s = gq_scale((device const ushort*)p.aux, step, l, i);
    return gq_round(fmt == GQ_INT4H ? float(int(u) - 8) * gq_int4h_scale(s, p.w0) : float(int(u) - int(1u << (bits - 1))) * gq_bf(s));
}

// Lane l's 32 weights (bf16 words) of step `step` of a pack in format `fmt`.
inline void gq_step(uint fmt, GqPack p, ulong step, uint l, thread uint* out) {
    if (fmt == GQ_TIERED || fmt == GQ_COMPACT) {
        gq_tiered(p, step, l, fmt == GQ_COMPACT, out);
    } else if (fmt == GQ_TWELVE) {
        gq_twelve(p, step, l, out);
    } else {
        for (uint i = 0; i < 32; i++) out[i] = gq_weight(fmt, p, step, l, i);
    }
}

// The pack [O, K] decoded to bf16, row-major, into out [O, K] (the CPU's unpack, for the checks). Groups (steps).
kernel void gq_unpack(device const uchar* data [[buffer(0)]], device const uchar* aux [[buffer(1)]], device const int* base [[buffer(2)]],
                      device ushort* out [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& fmt [[buffer(5)]], constant uint& aux_len [[buffer(6)]],
                      constant uint& w0 [[buffer(7)]], constant uint& w1 [[buffer(8)]], constant uint& w2 [[buffer(9)]],
                      uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    GqPack p = {data, aux, base, aux_len, w0, w1, w2};
    ulong step = g.x;
    uint ks = K / 16, rb = uint(step / ks), k = uint(step % ks);
    uint v[32];
    gq_step(fmt, p, step, l, v);
    for (uint i = 0; i < 32; i++) {
        uint2 at = gq_place(l, i);
        out[(ulong)(64 * rb + at.x) * K + 16 * k + at.y] = ushort(v[i]);
    }
}

// The embedding's rows of T tokens from a pack W [V, K] in a block layout (`fmt`): x[t, k] = W[token[t], k] times `scale` (a token past the last row
// reads the last: the host refuses it first). Groups (K / 32, T): a group the 32 columns of two steps, each lane the weight at its column (`gq_place`'s
// place read the other way).
kernel void gq_embed(device const uint* token [[buffer(0)]], device const uchar* data [[buffer(1)]], device const uchar* aux [[buffer(2)]],
                     device float* x [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& V [[buffer(5)]], constant uint& fmt [[buffer(6)]],
                     constant uint& w0 [[buffer(7)]], constant float& scale [[buffer(8)]], uint3 g [[threadgroup_position_in_grid]],
                     uint l [[thread_index_in_simdgroup]]) {
    GqPack p = {data, aux, nullptr, 0, w0, 0, 0};
    uint row = min(token[g.y], V - 1), r = row % 64, c = l % 16;
    ulong step = (ulong)(row / 64) * (K / 16) + 2 * g.x + l / 16;
    uint lane = 4 * (r % 8) + (c % 8) / 2, i = 4 * (r / 8) + 2 * (c / 8) + c % 2;
    x[(ulong)g.y * K + 32 * g.x + l] = gq_bf(gq_weight(fmt, p, step, lane, i)) * scale;
}

// The tokens a group of gq_product takes at once.
constant uint GQ_TOKENS = 8;

// y[t, o] = sum_k x[t, k] W[64 rb0 + o, k] for o < O, rows 64 rb0 to 64 rb0 + O of the pack W in format `fmt` (all of them, or a merged pack's part):
// x [T, K] f32, y [T, O] f32. Groups (O / 64, ceil(T / 8)): a group's row block of 64 rows for up to 8 tokens; each step of the row block decoded once into a tile, each lane then summing two rows (l, l + 32) over the tile's 16
// columns for each token, in order of k (f32 sums, fma).
kernel void gq_product(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const uchar* aux [[buffer(2)]],
                       device const int* base [[buffer(3)]], device float* y [[buffer(4)]], constant uint& K [[buffer(5)]], constant uint& O [[buffer(6)]],
                       constant uint& T [[buffer(7)]], constant uint& fmt [[buffer(8)]], constant uint& aux_len [[buffer(9)]], constant uint& w0 [[buffer(10)]],
                       constant uint& w1 [[buffer(11)]], constant uint& w2 [[buffer(12)]], constant uint& rb0 [[buffer(13)]],
                       uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    GqPack p = {data, aux, base, aux_len, w0, w1, w2};
    threadgroup float tile[1024];
    uint rb = rb0 + g.x, t0 = g.y * GQ_TOKENS, nt = min(GQ_TOKENS, T - t0), ks = K / 16;
    float acc[2][8];
    for (uint r = 0; r < 2; r++)
        for (uint t = 0; t < 8; t++) acc[r][t] = 0.0f;
    uint v[32];
    for (uint k = 0; k < ks; k++) {
        gq_step(fmt, p, (ulong)rb * ks + k, l, v);
        for (uint i = 0; i < 32; i++) {
            uint2 at = gq_place(l, i);
            tile[16 * at.x + at.y] = gq_bf(v[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < nt; t++) {
            device const float* xr = x + (ulong)(t0 + t) * K + 16 * k;
            for (uint r = 0; r < 2; r++) {
                threadgroup const float* wr = tile + 16 * (l + 32 * r);
                float s = acc[r][t];
                for (uint c = 0; c < 16; c++) s = fma(xr[c], wr[c], s);
                acc[r][t] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint t = 0; t < nt; t++)
        for (uint r = 0; r < 2; r++) y[(ulong)(t0 + t) * O + 64 * g.x + l + 32 * r] = acc[r][t];
}

// The experts' gather: y[j, o] = sum_k x[j / topk, k] W_e[o, k] for each pair j (a token and one of its `topk` experts, e = ids[j]), W_e rows
// e O to e O + O of a pack holding E experts' [O, K] matrices end to end ([E O, K], as a save packs a layer's experts). x [T, K] f32 (T = pairs /
// topk), ids [pairs], y [pairs, O]. Groups (O / 64, pairs): a group a row block of one pair's expert. An expert number past E (ids are a router's
// output) gives that pair's rows as zeros and reads no weight.
kernel void gq_gather(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const uchar* aux [[buffer(2)]],
                      device const int* base [[buffer(3)]], device float* y [[buffer(4)]], device const uint* ids [[buffer(5)]],
                      constant uint& K [[buffer(6)]], constant uint& O [[buffer(7)]], constant uint& E [[buffer(8)]], constant uint& topk [[buffer(9)]],
                      constant uint& fmt [[buffer(10)]], constant uint& aux_len [[buffer(11)]], constant uint& w0 [[buffer(12)]],
                      constant uint& w1 [[buffer(13)]], constant uint& w2 [[buffer(14)]], uint3 g [[threadgroup_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]) {
    GqPack p = {data, aux, base, aux_len, w0, w1, w2};
    threadgroup float tile[1024];
    uint j = g.y, e = ids[j], ks = K / 16;
    device float* yr = y + (ulong)j * O + 64 * g.x;
    if (e >= E) {
        yr[l] = 0.0f;
        yr[l + 32] = 0.0f;
        return;
    }
    ulong rb = (ulong)e * (O / 64) + g.x;
    device const float* xr = x + (ulong)(j / topk) * K;
    float acc[2] = {0.0f, 0.0f};
    uint v[32];
    for (uint k = 0; k < ks; k++) {
        gq_step(fmt, p, rb * ks + k, l, v);
        for (uint i = 0; i < 32; i++) {
            uint2 at = gq_place(l, i);
            tile[16 * at.x + at.y] = gq_bf(v[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < 2; r++) {
            threadgroup const float* wr = tile + 16 * (l + 32 * r);
            float s = acc[r];
            for (uint c = 0; c < 16; c++) s = fma(xr[16 * k + c], wr[c], s);
            acc[r] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    yr[l] = acc[0];
    yr[l + 32] = acc[1];
}

// The row layouts (pack.rs's pack_rows: i6r, i5r, i4r): a pack P [R, C] is a linear's weight turned, one input's weights to every output a row; row r
// `stride` bytes, run k of its 32 outputs four words of the codes' low four bits at 16 k, then at five and six bits their high bits at 16 runs + (bits -
// 4) 4 k; its scales bf16 a run, R x runs. The value of P[r, 32 k + i].
inline uint gq_row_value(device const uchar* data, device const ushort* blocks, uint bits, uint C, uint stride, uint r, uint k, uint i) {
    uint runs = C / 32, pr = i / 2, h = i % 2;
    device const uchar* row = data + (ulong)r * stride;
    uint lo = *(device const uint*)(row + 16 * k + 4 * (pr / 4));
    uint u = (lo >> (4 * (pr % 4) + 16 * h)) & 15u;
    uint hb = 4 * (bits - 4);
    if (bits == 6) u |= ((*(device const uint*)(row + 16 * runs + hb * k + 4 * (pr / 8)) >> (2 * (pr % 8) + 16 * h)) & 3u) << 4;
    if (bits == 5) u |= ((*(device const uint*)(row + 16 * runs + hb * k) >> (pr + 16 * h)) & 1u) << 4;
    uint s = blocks[(ulong)r * runs + k];
    return gq_round(float(int(u) - int(1u << (bits - 1))) * gq_bf(s));
}

// A row-layout pack P [R, C] decoded to bf16 as stored ([R, C], row-major: pack.rs's unpack_rows). Groups (C / 32, R).
kernel void gq_rows_unpack(device const uchar* data [[buffer(0)]], device const ushort* blocks [[buffer(1)]], device ushort* out [[buffer(2)]],
                           constant uint& C [[buffer(3)]], constant uint& bits [[buffer(4)]], constant uint& stride [[buffer(5)]],
                           uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    out[(ulong)g.y * C + 32 * g.x + l] = ushort(gq_row_value(data, blocks, bits, C, stride, g.y, g.x, l));
}

// y[t, o] = sum_r x[t, r] P[r, o] for a row-layout pack P [R, C] (the linear W = P turned: y = W x): x [T, R] f32, y [T, C] f32. Groups (C / 32, T):
// lane l the output 32 g.x + l, summed over r in order (f32, fma).
kernel void gq_rows_product(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const ushort* blocks [[buffer(2)]],
                            device float* y [[buffer(3)]], constant uint& R [[buffer(4)]], constant uint& C [[buffer(5)]], constant uint& bits [[buffer(6)]],
                            constant uint& stride [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const float* xr = x + (ulong)g.y * R;
    float a = 0.0f;
    for (uint r = 0; r < R; r++) a = fma(xr[r], gq_bf(gq_row_value(data, blocks, bits, C, stride, r, g.x, l)), a);
    y[(ulong)g.y * C + 32 * g.x + l] = a;
}

// The experts' gather of a row layout: y[j, o] = sum_r x[j / each, r] P[e R + r, o] for each pair j (e = ids[j]), P [E R, C] the packs of E experts one after
// another, each [R, C] (an expert's matrix turned: its R inputs by its C outputs). x [pairs / each, R] f32, y [pairs, C] f32. Groups (C / 32, pairs): lane l
// the output 32 g.x + l, summed over r in order; an input of 0 reads no weight. An expert past the last gives zeros and reads no weight.
kernel void gq_rows_gather(device const float* x [[buffer(0)]], device const uchar* data [[buffer(1)]], device const ushort* blocks [[buffer(2)]],
                           device float* y [[buffer(3)]], device const uint* ids [[buffer(4)]], constant uint& R [[buffer(5)]], constant uint& C [[buffer(6)]],
                           constant uint& bits [[buffer(7)]], constant uint& stride [[buffer(8)]], constant uint& E [[buffer(9)]],
                           constant uint& each [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint e = ids[g.y];
    device const float* xr = x + (ulong)(g.y / each) * R;
    float a = 0.0f;
    for (uint r = 0; e < E && r < R; r++)
        if (xr[r] != 0.0f) a = fma(xr[r], gq_bf(gq_row_value(data, blocks, bits, C, stride, e * R + r, g.x, l)), a);
    y[(ulong)g.y * C + 32 * g.x + l] = a;
}

// Hummingbird's codebook row layouts (glyd-gpu/src/codebook.rs: c3r, c2r): a matrix of neuron rows [N, C], row n's codes `bits` (3 or 2) bits each
// in a little-endian bitstream (cstride = C bits / 8 bytes a row), a bf16 scale a run of 32 (C / 32 a row), and 2^bits bf16 codebook entries of the
// row's own. Weight (n, j) = scale[n][j / 32] codebook[n][code], the product of two bf16 exact in f32: what the kernels multiply by.
inline float gq_cb_value(device const uchar* codes, device const ushort* scales, device const ushort* book, uint bits, uint C, uint n, uint j) {
    device const uchar* row = codes + (ulong)n * (C * bits / 8);
    uint c;
    if (bits == 2) {
        c = (row[j / 4] >> (2 * (j % 4))) & 3u;
    } else {
        device const uchar* g3 = row + 3 * (j / 8);
        uint w = uint(g3[0]) | uint(g3[1]) << 8 | uint(g3[2]) << 16;
        c = (w >> (3 * (j % 8))) & 7u;
    }
    return gq_bf(scales[(ulong)n * (C / 32) + j / 32]) * gq_bf(book[((ulong)n << bits) + c]);
}

// A codebook row pack decoded to f32 [N, C] (codebook.rs's decode_codebook_rows). Groups (C / 32, N).
kernel void gq_cb_decode(device const uchar* codes [[buffer(0)]], device const ushort* scales [[buffer(1)]], device const ushort* book [[buffer(2)]],
                         device float* out [[buffer(3)]], constant uint& C [[buffer(4)]], constant uint& bits [[buffer(5)]],
                         uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    out[(ulong)g.y * C + 32 * g.x + l] = gq_cb_value(codes, scales, book, bits, C, g.y, 32 * g.x + l);
}

// y[t, n] = sum_j x[t, j] W[n, j] for a codebook row pack W [N, C] held as the linear (an up matrix): x [T, C], y [T, N]. Groups (N, T): a SIMD group a
// value, its lanes over j (f32 sums). With `turned`, the pack is the linear turned (an experts' down matrix, held as its neurons' rows): y[t, c] = sum_n
// x[t, n] W[n, c], x [T, N], y [T, C]; groups (C / 32, T), a lane an output, summed over n in order.
kernel void gq_cb_product(device const float* x [[buffer(0)]], device const uchar* codes [[buffer(1)]], device const ushort* scales [[buffer(2)]],
                          device const ushort* book [[buffer(3)]], device float* y [[buffer(4)]], constant uint& N [[buffer(5)]], constant uint& C [[buffer(6)]],
                          constant uint& bits [[buffer(7)]], constant uint& turned [[buffer(8)]], uint3 g [[threadgroup_position_in_grid]],
                          uint l [[thread_index_in_simdgroup]]) {
    if (turned == 0) {
        device const float* xr = x + (ulong)g.y * C;
        float s = 0.0f;
        for (uint j = l; j < C; j += 32) s = fma(xr[j], gq_cb_value(codes, scales, book, bits, C, g.x, j), s);
        s = simd_sum(s);
        if (l == 0) y[(ulong)g.y * N + g.x] = s;
    } else {
        device const float* xr = x + (ulong)g.y * N;
        uint c = 32 * g.x + l;
        float s = 0.0f;
        for (uint n = 0; n < N; n++) s = fma(xr[n], gq_cb_value(codes, scales, book, bits, C, n, c), s);
        y[(ulong)g.y * C + c] = s;
    }
}

// MLX's affine layout as its files store it (mlx.core.quantize): a matrix [rows, K], a row's codes `bits` (1 to 6, or 8) bits each in one little-endian
// stream of 32-bit words (K bits / 32 words a row), a scale and a bias for each run of `group` codes, held in the file's own float type (`dt`: 0 bf16,
// 1 f16, 2 f32). Weight (r, k) = scale q + bias. K and `group` are multiples of 32, so 32 codes are whole words and of one group.
inline float gq_float(device const uchar* p, uint dt, ulong i) {
    if (dt == 0) return gq_bf(((device const ushort*)p)[i]);
    if (dt == 1) return float(((device const half*)p)[i]);
    return ((device const float*)p)[i];
}

// 32 codes from the words at `c`.
inline void gq_affine_codes(device const uint* c, uint bits, thread float* q) {
    uint mask = (1u << bits) - 1;
    for (uint i = 0; i < 32; i++) {
        uint b = i * bits, sh = b & 31;
        uint v = c[b >> 5] >> sh;
        if (sh + bits > 32) v |= c[(b >> 5) + 1] << (32 - sh);
        q[i] = float(v & mask);
    }
}

// The embedding's rows of T tokens from a matrix W [V, K] in MLX's layout: x[t, k] = W[token[t], k] times `scale` (a token past the last row reads the
// last). Groups (K / 32, T).
kernel void gq_affine_embed(device const uint* token [[buffer(0)]], device const uint* codes [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                            device const uchar* biases [[buffer(3)]], device float* x [[buffer(4)]], constant uint& K [[buffer(5)]],
                            constant uint& V [[buffer(6)]], constant uint& bits [[buffer(7)]], constant uint& group [[buffer(8)]],
                            constant uint& dt [[buffer(9)]], constant float& scale [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]],
                            uint l [[thread_index_in_simdgroup]]) {
    ulong row = min(token[g.y], V - 1), run = row * (K / group) + 32 * g.x / group;
    float q[32];
    gq_affine_codes(codes + (row * (K / 32) + g.x) * bits, bits, q);
    x[(ulong)g.y * K + 32 * g.x + l] = (gq_float(scales, dt, run) * q[l] + gq_float(biases, dt, run)) * scale;
}

// y[t, o] = sum_k x[t, k] W[o, k] for a matrix W [O, K] in MLX's layout: x [T, K] f32, y [T, O] f32. Groups (O, ceil(T / 8)): a SIMD group a row for up
// to 8 tokens, its lanes over runs of 32 codes; a run gives scale (sum q x) + bias (sum x), so no weight is rounded (f32 sums).
kernel void gq_affine_product(device const float* x [[buffer(0)]], device const uint* codes [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                              device const uchar* biases [[buffer(3)]], device float* y [[buffer(4)]], constant uint& K [[buffer(5)]],
                              constant uint& O [[buffer(6)]], constant uint& T [[buffer(7)]], constant uint& bits [[buffer(8)]],
                              constant uint& group [[buffer(9)]], constant uint& dt [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]],
                              uint l [[thread_index_in_simdgroup]]) {
    uint t0 = g.y * GQ_TOKENS, nt = min(GQ_TOKENS, T - t0);
    device const uint* w = codes + (ulong)g.x * (K / 32 * bits);
    ulong run0 = (ulong)g.x * (K / group);
    float acc[8];
    for (uint t = 0; t < 8; t++) acc[t] = 0.0f;
    float q[32];
    for (uint r = l; r < K / 32; r += 32) {
        gq_affine_codes(w + r * bits, bits, q);
        float sc = gq_float(scales, dt, run0 + 32 * r / group), bi = gq_float(biases, dt, run0 + 32 * r / group);
        for (uint t = 0; t < nt; t++) {
            device const float* xr = x + (ulong)(t0 + t) * K + 32 * r;
            float d = 0.0f, s = 0.0f;
            for (uint i = 0; i < 32; i++) {
                d = fma(xr[i], q[i], d);
                s += xr[i];
            }
            acc[t] = fma(sc, d, fma(bi, s, acc[t]));
        }
    }
    for (uint t = 0; t < nt; t++) {
        float s = simd_sum(acc[t]);
        if (l == 0) y[(ulong)(t0 + t) * O + g.x] = s;
    }
}

// The experts' gather over a stack of E experts' [O, K] matrices in MLX's layout, end to end: y[j, at + o] = sum_k x[j / topk, k] W_e[o, k] for each pair
// j (e = ids[j]), y [pairs, W]. Groups (O, pairs). An expert past the last gives zeros and reads no weight.
kernel void gq_affine_gather(device const float* x [[buffer(0)]], device const uint* codes [[buffer(1)]], device const uchar* scales [[buffer(2)]],
                             device const uchar* biases [[buffer(3)]], device float* y [[buffer(4)]], device const uint* ids [[buffer(5)]],
                             constant uint& K [[buffer(6)]], constant uint& O [[buffer(7)]], constant uint& E [[buffer(8)]],
                             constant uint& topk [[buffer(9)]], constant uint& bits [[buffer(10)]], constant uint& group [[buffer(11)]],
                             constant uint& dt [[buffer(12)]], constant uint& W [[buffer(13)]], constant uint& at [[buffer(14)]],
                             uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint j = g.y, e = ids[j];
    float acc = 0.0f;
    if (e < E) {
        ulong row = (ulong)e * O + g.x;
        device const uint* w = codes + row * (K / 32 * bits);
        ulong run0 = row * (K / group);
        device const float* xr = x + (ulong)(j / topk) * K;
        float q[32];
        for (uint r = l; r < K / 32; r += 32) {
            gq_affine_codes(w + r * bits, bits, q);
            float d = 0.0f, s = 0.0f;
            for (uint i = 0; i < 32; i++) {
                d = fma(xr[32 * r + i], q[i], d);
                s += xr[32 * r + i];
            }
            acc = fma(gq_float(scales, dt, run0 + 32 * r / group), d, fma(gq_float(biases, dt, run0 + 32 * r / group), s, acc));
        }
        acc = simd_sum(acc);
    }
    if (l == 0) y[(ulong)j * W + at + g.x] = acc;
}
