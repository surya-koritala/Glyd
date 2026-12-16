// The Metal backend's kernels of a mixture of experts and of the attention it is run with (#187): the router's choice and weights, the gated
// activation of the gathered experts' rows, the weighted sum, and causal attention under a window with a learned sink a head. The experts' products
// are formats.metal's gq_gather. Correct first: every kernel is one SIMD group of 32 threads a group, f32 throughout; nothing is tuned.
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
    for (uint e = l; e < E; e += 32) m = max(m, z[e]);
    m = simd_max(m);
    float s = 0.0f;
    for (uint e = l; e < E; e += 32) s += exp(z[e] - m);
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
            float v = score == 1 ? 1.0f / (1.0f + exp(-z[e])) : (score == 0 ? exp(z[e] - m) / s : z[e]);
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
        for (uint k = 0; k < topk; k++) wt[k] = exp(wt[k] - top);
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
    out[i] = a / (1.0f + exp(-a)) * x[r * 2 * I + I + c];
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

// Causal attention as kernels.metal's `attention`, a query at position p reading the positions of its window (p - W + 1 ..= p; all where W is 0), and
// where `sink` a learned logit a head (sinks [H]) taking part in the softmax and attending to nothing. q [T, H, hd], keys [ctx, KV, hd], values [ctx, KV,
// vd], out [T, H, vd]. Groups (H, T). vd at most 256 (larger reads none); a position at or past ctx reads the cache's ctx rows alone.
kernel void attention_ws(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]], device const float* vc [[buffer(2)]],
                         device float* out [[buffer(3)]], device const uint* pos [[buffer(4)]], constant uint& H [[buffer(5)]],
                         constant uint& KV [[buffer(6)]], constant uint& hd [[buffer(7)]], constant uint& vd [[buffer(8)]], constant float& scale [[buffer(9)]],
                         constant uint& W [[buffer(10)]], device const float* sinks [[buffer(11)]], constant uint& sink [[buffer(12)]],
                         constant uint& ctx [[buffer(13)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    // (as `attention`: the key head, the position and the values' width clamped to what the buffers hold, whatever the launch was given; the host
    // refuses such a launch first)
    uint group = max(H / max(KV, 1u), 1u);
    uint h = g.x, t = g.y, kvh = min(h / group, max(KV, 1u) - 1), p = min(pos[t], max(ctx, 1u) - 1);
    if (vd > 256 || ctx == 0) return;
    uint j0 = (W == 0 || p + 1 <= W) ? 0 : p + 1 - W;
    device const float* qr = q + ((ulong)t * H + h) * hd;
    float m = -INFINITY, s = 0.0f;
    float acc[256];
    for (uint d = 0; d < vd; d++) acc[d] = 0.0f;
    for (uint j = j0 + l; j <= p; j += 32) {
        device const float* kr = kc + ((ulong)j * KV + kvh) * hd;
        float z = 0.0f;
        for (uint d = 0; d < hd; d++) z = fma(qr[d], kr[d], z);
        z *= scale;
        float mn = max(m, z), c = exp(m - mn), e = exp(z - mn);
        s = s * c + e;
        device const float* vr = vc + ((ulong)j * KV + kvh) * vd;
        for (uint d = 0; d < vd; d++) acc[d] = fma(e, vr[d], acc[d] * c);
        m = mn;
    }
    float M = simd_max(m);
    float sk = sink != 0 ? sinks[h] : -INFINITY;
    float Mt = max(M, sk);
    float c = m == -INFINITY ? 0.0f : exp(m - Mt);
    float S = simd_sum(s * c) + (sink != 0 ? exp(sk - Mt) : 0.0f);
    device float* o = out + ((ulong)t * H + h) * vd;
    for (uint d = 0; d < vd; d++) {
        float v = simd_sum(acc[d] * c);
        if (l == 0) o[d] = v / S;
    }
}
