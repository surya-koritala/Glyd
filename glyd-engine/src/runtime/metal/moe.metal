// The Metal backend's kernels of a mixture of experts (#187): the router's choice and weights, the gated activation of the gathered experts' rows, the
// weighted sum. The experts' products are formats.metal's gq_gather. Correct first: every kernel is one SIMD group of 32 threads a group, f32 throughout; nothing is tuned.
#include <metal_stdlib>
using namespace metal;

// The routers this takes (`score`): a softmax over every expert's logit (0), a sigmoid of each (1), a softmax over the chosen logits alone (2).
// Each token's `topk` best experts by their score (by their logit for 2), the higher first and the smaller expert first among equals; each weighed by
// its score, divided by the chosen scores' sum (+ 1e-20) where `renorm`, times `scale`. logits [T, E], ids [T, topk], w [T, topk]. Groups (T): lane 0
// does the choice (E at most a few hundred).
kernel void moe_route(device const float* logits [[buffer(0)]], device uint* ids [[buffer(1)]], device float* w [[buffer(2)]],
                      constant uint& E [[buffer(3)]], constant uint& topk [[buffer(4)]], constant uint& score [[buffer(5)]],
                      constant uint& renorm [[buffer(6)]], constant float& scale [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]) {
    device const float* z = logits + (ulong)g.x * E;
    // the softmax's largest and its sum over every expert (score 0), across the lanes
    float m = -INFINITY;
    for (uint e = l; e < E; e += 32) m = fast::max(m, z[e]);
    m = simd_max(m);
    float s = 0.0f;
    for (uint e = l; e < E; e += 32) s += fast::exp(z[e] - m);
    s = simd_sum(s);
    if (l != 0) return;
    device uint* id = ids + (ulong)g.x * topk;
    device float* wt = w + (ulong)g.x * topk;
    float sum = 0.0f;
    for (uint k = 0; k < topk; k++) {
        uint best = E;
        float bv = -INFINITY;
        for (uint e = 0; e < E; e++) {
            bool taken = false;
            for (uint j = 0; j < k; j++) taken = taken || id[j] == e;
            float v = score == 1 ? 1.0f / (1.0f + fast::exp(-z[e])) : (score == 0 ? fast::exp(z[e] - m) / s : z[e]);
            if (!taken && (best == E || v > bv)) {
                best = e;
                bv = v;
            }
        }
        id[k] = best;
        wt[k] = bv;
    }
    if (score == 2) {
        float top = wt[0];
        for (uint k = 0; k < topk; k++) wt[k] = fast::exp(wt[k] - top);
    }
    for (uint k = 0; k < topk; k++) sum += wt[k];
    bool div = renorm != 0 || score == 2;
    for (uint k = 0; k < topk; k++) wt[k] = (div ? wt[k] / (sum + (score == 2 ? 0.0f : 1e-20f)) : wt[k]) * scale;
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
