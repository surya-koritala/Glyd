// Causal attention over a sequence's cached keys and values: one kernel for a token or a few, one for the tokens of a prompt eight by eight. Both take grouped
// key heads, a window and a learned sink a head, by the same rule: a query at position p reads the positions of its window (p - W + 1 ..= p; all of them where
// W is 0); the softmax is a running one in f32 over blocks of positions (the largest score so far, the sum of the exponentials under it, the values weighed
// by them), so any context takes the same room; a sink is a score that attends to nothing, which the running softmax begins with.
//
// q [T, H, hd], keys [ctx, KV, hd], values [ctx, KV, vd], out [T, H, vd], pos [T], sinks [H]. vd at most 256. The key head, the position and the values'
// width are clamped to what the buffers hold, whatever the launch was given; the host refuses such a launch first.
#include <metal_stdlib>
using namespace metal;

// A score below every other: its exponential under any largest is 0. (Not an infinity: the kernels are compiled with the arithmetic that has none.)
constant float LOWEST = -FLT_MAX;

// The first position that a query at position p reads under a window of W.
inline uint reads_from(uint p, uint W) { return W == 0 || p < W ? 0 : p + 1 - W; }

// The most SIMD groups of a group of attention_few: each a part of the positions.
constant uint AT_PARTS = 16;

// Groups (KV, T): of a token, `HEADS` of the query heads that read one key head (those from `skip` on), so that a key and a value are loaded once for all of
// them; of up to AT_PARTS SIMD groups, each with as many of the blocks of 8 positions as the others (or one fewer): a head alone is too little work at once
// to keep the GPU's cores reading. The lanes share a head's width, so that a load is a row's 32 values side by side; every lane knows a block's scores, then
// weighs its own of the values' numbers by them. The parts' softmaxes are made one at the end, in order (`mixes` [parts, HEADS, vd], a part's sums).
template <uint HEADS>
kernel void attention_few(device const float* q [[buffer(0)]], device const float* keys [[buffer(1)]], device const float* values [[buffer(2)]],
                          device float* out [[buffer(3)]], device const uint* pos [[buffer(4)]], constant uint& H [[buffer(5)]],
                          constant uint& KV [[buffer(6)]], constant uint& hd [[buffer(7)]], constant uint& vd [[buffer(8)]],
                          constant float& scale [[buffer(9)]], constant uint& ctx [[buffer(10)]], constant uint& W [[buffer(11)]],
                          device const float* sinks [[buffer(12)]], constant uint& sink [[buffer(13)]], constant uint& skip [[buffer(14)]],
                          threadgroup float* mixes [[threadgroup(0)]], uint3 g [[threadgroup_position_in_grid]],
                          uint l [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]],
                          uint parts [[simdgroups_per_threadgroup]]) {
    uint head = g.x, h = head * (H / max(KV, 1u)) + skip, p = min(pos[g.y], ctx - 1);
    if (vd > 256 || ctx == 0 || h + HEADS > H) return;
    threadgroup float tops[AT_PARTS][HEADS], sums[AT_PARTS][HEADS];
    bool sunk = sink != 0 && part == 0;
    float most[HEADS], sum[HEADS], mixed[8][HEADS];
#pragma clang loop unroll(full)
    for (uint e = 0; e < HEADS; e++) {
        most[e] = sunk ? sinks[h + e] : LOWEST;
        sum[e] = sunk ? 1.0f : 0.0f;
#pragma clang loop unroll(full)
        for (uint k = 0; k < 8; k++) mixed[k][e] = 0.0f;
    }
    device const float* query = q + ((ulong)g.y * H + h) * hd;
    ulong next_key = (ulong)KV * hd, next_value = (ulong)KV * vd;
    uint from = reads_from(p, W), blocks = (p - from) / 8 + 1;
    for (uint b = blocks * part / parts; b < blocks * (part + 1) / parts; b++) {
        // (a block past the token's position reads that position again, and weighs it nothing)
        uint block = from + 8 * b, here = p - block;
        device const float* key = keys + ((ulong)block * KV + head) * hd;
        device const float* value = values + ((ulong)block * KV + head) * vd;
        float4 z[HEADS][2];
#pragma clang loop unroll(full)
        for (uint e = 0; e < HEADS; e++) z[e][0] = z[e][1] = 0.0f;
        for (uint d = l; d < hd; d += 32) {
            float4 a = float4(key[d], key[min(1u, here) * next_key + d], key[min(2u, here) * next_key + d], key[min(3u, here) * next_key + d]);
            float4 c = float4(key[min(4u, here) * next_key + d], key[min(5u, here) * next_key + d], key[min(6u, here) * next_key + d],
                              key[min(7u, here) * next_key + d]);
#pragma clang loop unroll(full)
            for (uint e = 0; e < HEADS; e++) {
                float x = query[e * hd + d];
                z[e][0] = fma(x, a, z[e][0]);
                z[e][1] = fma(x, c, z[e][1]);
            }
        }
        bool4 low = uint4(0, 1, 2, 3) <= here, high = uint4(4, 5, 6, 7) <= here;
        float kept[HEADS];
#pragma clang loop unroll(full)
        for (uint e = 0; e < HEADS; e++) {
            z[e][0] = select(float4(LOWEST), simd_sum(z[e][0]) * scale, low);
            z[e][1] = select(float4(LOWEST), simd_sum(z[e][1]) * scale, high);
            float4 top = fast::max(z[e][0], z[e][1]);
            float now = fast::max(most[e], fast::max(fast::max(top[0], top[1]), fast::max(top[2], top[3])));
            kept[e] = fast::exp(most[e] - now);
            z[e][0] = select(float4(0.0f), fast::exp(z[e][0] - now), low);
            z[e][1] = select(float4(0.0f), fast::exp(z[e][1] - now), high);
            sum[e] = sum[e] * kept[e] + dot(z[e][0] + z[e][1], float4(1.0f));
            most[e] = now;
        }
        for (uint k = 0; 32 * k + l < vd; k++) {
            uint d = 32 * k + l;
            float4 a = float4(value[d], value[min(1u, here) * next_value + d], value[min(2u, here) * next_value + d], value[min(3u, here) * next_value + d]);
            float4 c = float4(value[min(4u, here) * next_value + d], value[min(5u, here) * next_value + d], value[min(6u, here) * next_value + d],
                              value[min(7u, here) * next_value + d]);
#pragma clang loop unroll(full)
            for (uint e = 0; e < HEADS; e++) mixed[k][e] = fma(mixed[k][e], kept[e], dot(z[e][0], a) + dot(z[e][1], c));
        }
    }
#pragma clang loop unroll(full)
    for (uint e = 0; e < HEADS; e++) {
        if (l == 0) {
            tops[part][e] = most[e];
            sums[part][e] = sum[e];
        }
        for (uint k = 0; 32 * k + l < vd; k++) mixes[(part * HEADS + e) * vd + 32 * k + l] = mixed[k][e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part != 0) return;
    for (uint e = 0; e < HEADS; e++) {
        float top = tops[0][e], all = 0.0f, share[AT_PARTS];
        for (uint i = 1; i < parts; i++) top = fast::max(top, tops[i][e]);
        for (uint i = 0; i < parts; i++) {
            share[i] = fast::exp(tops[i][e] - top);
            all += sums[i][e] * share[i];
        }
        device float* o = out + ((ulong)g.y * H + h + e) * vd;
        for (uint d = l; d < vd; d += 32) {
            float a = 0.0f;
            for (uint i = 0; i < parts; i++) a = fma(mixes[(i * HEADS + e) * vd + d], share[i], a);
            o[d] = a / all;
        }
    }
}
#define ATTENTION_FEW(HEADS) \
    template [[host_name("attention_few_" #HEADS)]] kernel void attention_few<HEADS>( \
        device const float*, device const float*, device const float*, device float*, device const uint*, constant uint&, constant uint&, constant uint&, \
        constant uint&, constant float&, constant uint&, constant uint&, device const float*, constant uint&, constant uint&, threadgroup float*, uint3, uint, uint, uint);
ATTENTION_FEW(1) ATTENTION_FEW(2) ATTENTION_FEW(3) ATTENTION_FEW(4) ATTENTION_FEW(5) ATTENTION_FEW(8)

// Groups (T / (8 EIGHTS), H): a head of 8 `EIGHTS` tokens at rising positions, for heads (hd and vd) of a multiple of 8 values, at most 8 `WIDTH`; the caches of
// ctx rounded up to a multiple of 8 rows. The scores and the weighed values are products of 8 x 8 matrices (tokens by positions, tokens by values), the
// queries and the sums held in registers; between them each lane takes one token's scores of eight of the block's positions. A head's groups follow one
// another, so that they read the same keys while those are in the GPU's cache. The loops over a SIMD group's matrices are unrolled (products.metal's `many`).
template <uint WIDTH, uint EIGHTS>
kernel void attention_many(device const float* q [[buffer(0)]], device const float* keys [[buffer(1)]], device const float* values [[buffer(2)]],
                           device float* out [[buffer(3)]], device const uint* pos [[buffer(4)]], constant uint& H [[buffer(5)]],
                           constant uint& KV [[buffer(6)]], constant uint& hd [[buffer(7)]], constant uint& vd [[buffer(8)]],
                           constant float& scale [[buffer(9)]], constant uint& ctx [[buffer(10)]], constant uint& W [[buffer(11)]],
                           device const float* sinks [[buffer(12)]], constant uint& sink [[buffer(13)]], uint3 g [[threadgroup_position_in_grid]],
                           uint l [[thread_index_in_simdgroup]]) {
    if (hd > 8 * WIDTH || vd > 8 * WIDTH || ctx == 0) return;
    uint h = g.y, head = min(h / max(H / max(KV, 1u), 1u), max(KV, 1u) - 1), first = 8 * EIGHTS * g.x, token = l % 8, eighth = l / 8;
    threadgroup float weight[EIGHTS][4][64], diagonal[EIGHTS][64];
    simdgroup_float8x8 query[EIGHTS][WIDTH], mixed[EIGHTS][WIDTH];
    float most[EIGHTS], sum[EIGHTS];
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++) {
        most[e] = sink != 0 ? sinks[h] : LOWEST;
        sum[e] = sink != 0 ? 1.0f : 0.0f;
#pragma clang loop unroll(full)
        for (uint d = 0; d < WIDTH; d++) {
            mixed[e][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (8 * d < hd) simdgroup_load(query[e][d], q + ((ulong)(first + 8 * e) * H + h) * hd + 8 * d, (ulong)H * hd);
        }
        for (uint i = 2 * eighth; i < 2 * eighth + 2; i++) diagonal[e][8 * token + i] = 0.0f;
    }
    uint last = min(pos[first + 8 * EIGHTS - 1], ctx - 1);
    for (uint block = reads_from(min(pos[first], ctx - 1), W) / 32 * 32; block <= last; block += 32) {
        uint eighths = min(4u, (last - block) / 8 + 1);
        for (uint i = 0; i < eighths; i++) {
            device const float* key = keys + ((ulong)(block + 8 * i) * KV + head) * hd;
            simdgroup_float8x8 k, z[EIGHTS];
#pragma clang loop unroll(full)
            for (uint e = 0; e < EIGHTS; e++) z[e] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#pragma clang loop unroll(full)
            for (uint d = 0; d < WIDTH; d++) {
                if (8 * d >= hd) continue;
                simdgroup_load(k, key + 8 * d, (ulong)KV * hd, ulong2(0), true);
#pragma clang loop unroll(full)
                for (uint e = 0; e < EIGHTS; e++) simdgroup_multiply_accumulate(z[e], query[e][d], k, z[e]);
            }
#pragma clang loop unroll(full)
            for (uint e = 0; e < EIGHTS; e++) simdgroup_store(z[e], weight[e][i], 8);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
        for (uint e = 0; e < EIGHTS; e++) {
            // (this lane's token at eight positions; the four lanes of a token agree on the largest and on the sum)
            uint p = min(pos[first + 8 * e + token], ctx - 1), from = reads_from(p, W);
            threadgroup float* mine = weight[e][eighth] + 8 * token;
            float score[8], top = LOWEST, here = 0.0f;
            for (uint j = 0; j < 8; j++) {
                uint at = block + 8 * eighth + j;
                score[j] = at >= from && at <= p ? mine[j] * scale : LOWEST;
                top = fast::max(top, score[j]);
            }
            top = fast::max(top, simd_shuffle_xor(top, 8));
            top = fast::max(top, simd_shuffle_xor(top, 16));
            float now = fast::max(most[e], top), kept = fast::exp(most[e] - now);
            for (uint j = 0; j < 8; j++) {
                float w = score[j] == LOWEST ? 0.0f : fast::exp(score[j] - now);
                mine[j] = w;
                here += w;
            }
            here += simd_shuffle_xor(here, 8);
            here += simd_shuffle_xor(here, 16);
            sum[e] = sum[e] * kept + here;
            most[e] = now;
            // (the sums so far under the new largest)
            if (simd_any(kept != 1.0f)) {
                if (eighth == 0) diagonal[e][9 * token] = kept;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 by;
                simdgroup_load(by, diagonal[e], 8);
#pragma clang loop unroll(full)
                for (uint d = 0; d < WIDTH; d++) simdgroup_multiply(mixed[e][d], by, mixed[e][d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < eighths; i++) {
            device const float* value = values + ((ulong)(block + 8 * i) * KV + head) * vd;
            simdgroup_float8x8 v, w[EIGHTS];
#pragma clang loop unroll(full)
            for (uint e = 0; e < EIGHTS; e++) simdgroup_load(w[e], weight[e][i], 8);
#pragma clang loop unroll(full)
            for (uint d = 0; d < WIDTH; d++) {
                if (8 * d >= vd) continue;
                simdgroup_load(v, value + 8 * d, (ulong)KV * vd);
#pragma clang loop unroll(full)
                for (uint e = 0; e < EIGHTS; e++) simdgroup_multiply_accumulate(mixed[e][d], w[e], v, mixed[e][d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma clang loop unroll(full)
    for (uint e = 0; e < EIGHTS; e++) {
        if (eighth == 0) diagonal[e][9 * token] = 1.0f / sum[e];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 by;
        simdgroup_load(by, diagonal[e], 8);
#pragma clang loop unroll(full)
        for (uint d = 0; d < WIDTH; d++) {
            if (8 * d >= vd) continue;
            simdgroup_multiply(mixed[e][d], by, mixed[e][d]);
            simdgroup_store(mixed[e][d], out + ((ulong)(first + 8 * e) * H + h) * vd + 8 * d, (ulong)H * vd);
        }
    }
}
#define ATTENTION(WIDTH, EIGHTS) \
    template [[host_name("attention_many_" #WIDTH "_" #EIGHTS)]] kernel void attention_many<WIDTH, EIGHTS>( \
        device const float*, device const float*, device const float*, device float*, device const uint*, constant uint&, constant uint&, constant uint&, \
        constant uint&, constant float&, constant uint&, constant uint&, device const float*, constant uint&, uint3, uint);
ATTENTION(8, 1) ATTENTION(8, 2) ATTENTION(16, 1) ATTENTION(16, 2)
