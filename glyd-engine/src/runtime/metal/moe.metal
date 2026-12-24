// The Metal backend's kernels of a mixture of experts (#187): the router's choice and weights, the gated activation of the gathered experts' rows, the
// weighted sum. The experts' products are products.metal's `experts` for the layouts of six, five and four bits and 16-bit weights,
// formats.metal's gq_gather for the others. Every kernel here is one SIMD group of 32 threads a group, f32 throughout.
#include <metal_stdlib>
using namespace metal;

// The routers this takes (`score`): a softmax over every expert's logit (0), a sigmoid of each (1), a softmax over the chosen logits alone (2).
// Each token's `topk` best experts by their score (by their logit for 2), the higher first and the smaller expert first among equals; each weighed by
// its score, divided by the chosen scores' sum (+ 1e-20) where `renorm`, times `scale`. logits [T, E], ids [T, topk], w [T, topk]. Groups (T): a lane holds
// the scores of the experts l, l + 32, ... (E at most 1,024, topk at most 32), and the lanes agree on the best one left, topk times. `alone`: the pass is one
// token, whose experts are each another, and list [topk] and runs [topk, 3] are its plan as `moe_plan` below makes them: a run a pair.
kernel void moe_route(device const float* logits [[buffer(0)]], device uint* ids [[buffer(1)]], device float* w [[buffer(2)]],
                      constant uint& E [[buffer(3)]], constant uint& topk [[buffer(4)]], constant uint& score [[buffer(5)]],
                      constant uint& renorm [[buffer(6)]], constant float& scale [[buffer(7)]], constant uint& alone [[buffer(8)]],
                      device uint* list [[buffer(9)]], device packed_uint3* runs [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]) {
    device const float* z = logits + (ulong)g.x * E;
    float v[32], wt[32];
    uint own = l < E ? (E - 1 - l) / 32 + 1 : 0, taken = 0;
    for (uint i = 0; i < own; i++) v[i] = z[32 * i + l];
    // the softmax's largest and its sum over every expert (score 0), across the lanes
    if (score == 0) {
        float m = -INFINITY, s = 0.0f;
        for (uint i = 0; i < own; i++) m = fast::max(m, v[i]);
        m = simd_max(m);
        for (uint i = 0; i < own; i++) s += v[i] = fast::exp(v[i] - m);
        s = simd_sum(s);
        for (uint i = 0; i < own; i++) v[i] /= s;
    } else if (score == 1)
        for (uint i = 0; i < own; i++) v[i] = 1.0f / (1.0f + fast::exp(-v[i]));
    device uint* id = ids + (ulong)g.x * topk;
    for (uint k = 0; k < topk; k++) {
        uint mine = E;
        float bv = -INFINITY;
        for (uint i = 0; i < own; i++)
            if (!(taken >> i & 1) && (mine == E || v[i] > bv)) {
                mine = 32 * i + l;
                bv = v[i];
            }
        float most = simd_max(bv);
        uint best = simd_min(mine < E && bv == most ? mine : E);
        // (no score left that is a number: the smallest expert left, so that a token's experts are each another whatever its scores are)
        if (best >= E) best = min(simd_min(mine), E - 1);
        if (best % 32 == l) taken |= 1u << (best / 32);
        wt[k] = most;
        if (l == 0) id[k] = best;
        if (l == 0 && alone != 0) {
            list[k] = k;
            runs[k] = packed_uint3(best, k, 1);
        }
    }
    if (l != 0) return;
    device float* to = w + (ulong)g.x * topk;
    if (score == 2)
        for (uint k = topk; k-- > 0;) wt[k] = fast::exp(wt[k] - wt[0]);
    float sum = 0.0f;
    for (uint k = 0; k < topk; k++) sum += wt[k];
    bool div = renorm != 0 || score == 2;
    for (uint k = 0; k < topk; k++) to[k] = (div ? wt[k] / (sum + (score == 2 ? 0.0f : 1e-20f)) : wt[k]) * scale;
}

// The plan of the experts' products (`experts`, products.metal) of P pairs whose experts are ids [P], of E (one past the last counted as E): list [P], the
// pairs, those of expert 0 first, then 1's and so on; runs [R, 3], each a run of at most 16 pairs of one expert (its expert, its first place in the list,
// its pairs), those left over with none. R at least the experts chosen and a sixteenth of the pairs. One group; count: E + 1 words.
kernel void moe_plan(device const uint* ids [[buffer(0)]], device uint* list [[buffer(1)]], device packed_uint3* runs [[buffer(2)]],
                     constant uint& P [[buffer(3)]], constant uint& E [[buffer(4)]], constant uint& R [[buffer(5)]],
                     threadgroup atomic_uint* count [[threadgroup(0)]], uint l [[thread_index_in_simdgroup]]) {
    for (uint e = l; e <= E; e += 32) atomic_store_explicit(&count[e], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = l; p < P; p += 32) atomic_fetch_add_explicit(&count[min(ids[p], E)], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // (32 experts at a time: each one's first place in the list, which takes its count's place, and its runs)
    uint first = 0, row = 0;
    for (uint at = 0; at <= E; at += 32) {
        uint e = at + l, n = e <= E ? atomic_load_explicit(&count[e], memory_order_relaxed) : 0, own = (n + 15) / 16;
        uint from = first + simd_prefix_exclusive_sum(n), r = row + simd_prefix_exclusive_sum(own);
        for (uint i = 0; i < own && r + i < R; i++) runs[r + i] = packed_uint3(e, from + 16 * i, min(16u, n - 16 * i));
        if (e <= E) atomic_store_explicit(&count[e], from, memory_order_relaxed);
        first += simd_sum(n);
        row += simd_sum(own);
    }
    for (uint r = row + l; r < R; r += 32) runs[r] = packed_uint3(0, 0, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = l; p < P; p += 32) list[atomic_fetch_add_explicit(&count[min(ids[p], E)], 1, memory_order_relaxed)] = p;
}

// out [R, I] = silu(x[:, :I]) x[:, I:] for x [R, 2I] (a gated MLP's gate rows first, then its up rows). Groups (ceil(R I / 32)).
kernel void silu_halves(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], constant uint& R [[buffer(2)]], constant uint& I [[buffer(3)]],
                        uint3 grp [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    ulong i = (ulong)grp.x * 32 + l;
    if (i >= (ulong)R * I) return;
    ulong r = i / I, c = i % I;
    float a = x[r * 2 * I + c];
    out[i] = a / (1.0f + fast::exp(-a)) * x[r * 2 * I + I + c];
}

// o[t, d] = sum_j w[t topk + j] y[t topk + j, d] (+ s[t, d] where `shared`), the experts' outputs weighed and summed in the order chosen, the shared
// expert's after them. y [T topk, D], w [T topk], s [T, D], o [T, D]. Groups (ceil(D / 32), T).
kernel void moe_sum(device const float* y [[buffer(0)]], device const float* w [[buffer(1)]], device const float* sh [[buffer(2)]], device float* o [[buffer(3)]],
                    constant uint& D [[buffer(4)]], constant uint& topk [[buffer(5)]], constant uint& shared [[buffer(6)]],
                    uint3 grp [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint d = grp.x * 32 + l, t = grp.y;
    if (d >= D) return;
    float a = 0.0f;
    for (uint j = 0; j < topk; j++) a = fma(w[(ulong)t * topk + j], y[((ulong)t * topk + j) * D + d], a);
    if (shared != 0) a += sh[(ulong)t * D + d];
    o[(ulong)t * D + d] = a;
}
