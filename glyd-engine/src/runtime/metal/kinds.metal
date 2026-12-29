// The Metal backend's kernels of the layer kinds beside plain attention, SwiGLU and its experts (src/runtime/kinds.rs), written once a kind and named by it:
// a value put through an activation, with another or with a weight; two values mixed; a part of a row; every norm; a causal convolution a channel; the
// delta rule of a linear attention; Mamba-2's scan; a router's choice in its other forms. Every kernel is one SIMD group of 32 threads a group, f32
// throughout, its sums in the order the CPU reference adds them where a lane has the whole sum. A kind's numbers come in one struct, whose fields the
// launchers (launch.rs) write in this order.
#include <metal_stdlib>
using namespace metal;

// log(1 + y) and exp(x) - 1 to a float's last places near 0, where the plain forms lose them (the standard correction by the rounding of 1 + y; it holds
// because the source is compiled as written).
inline float log1p_of(float y) {
    float u = 1.0f + y;
    return u == 1.0f ? y : y * log(u) / (u - 1.0f);
}
inline float expm1_of(float x) {
    float u = exp(x);
    if (u == 1.0f) return x;
    return u - 1.0f == -1.0f ? -1.0f : (u - 1.0f) * x / log(u);
}
inline float sigmoid_of(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_of(float x) { return x > 20.0f ? x : log1p_of(exp(x)); }
// 1 - erf(z) for z at least 0, to within 1.2e-7 of itself (the Chebyshev fit of reference::erf).
inline float erfc_of(float z) {
    float t = 1.0f / (1.0f + 0.5f * z);
    float p = 0.17087277f;
    p = p * t - 0.82215223f;
    p = p * t + 1.48851587f;
    p = p * t - 1.13520398f;
    p = p * t + 0.27886807f;
    p = p * t - 0.18628806f;
    p = p * t + 0.09678418f;
    p = p * t + 0.37409196f;
    p = p * t + 1.00002368f;
    p = p * t - 1.26551223f;
    return t * exp(-z * z + p);
}

// tanh, which is 1 to a float's last place long before its argument's exponentials leave a float's range.
inline float tanh_of(float x) { return tanh(clamp(x, -20.0f, 20.0f)); }

// The E4M3 value nearest x, a tie to the even one: its values from 2^-6 on have three bits after the first, those below are 2^-9 apart, the largest is 448.
inline float e4m3_of(float x) {
    float a = fabs(x), step = exp2(-9.0f);
    if (a >= 448.0f) return copysign(448.0f, x);
    if (a >= 0.015625f) step = as_type<float>((as_type<uint>(a) & 0x7f800000u) - (3u << 23));
    return copysign(rint(a / step) * step, x);
}

// An activation by its number (launch.rs `Through`): 0 the value itself, 1 sigmoid, 2 SiLU, 3 GELU by tanh, 4 GELU, 5 x sigmoid(1.702 x), 6 relu squared,
// 7 situ's gate factor (beta n[0]), 8 the sharpened SwiGLU's (alpha n[0]), 9 the xIELU (alpha_p, alpha_n, beta, eps), 10 x rounded to
// bf16, 11 x rounded to E4M3.
inline float activation(uint f, float x, constant float* n) {
    switch (f) {
        case 1: return sigmoid_of(x);
        case 2: return x * sigmoid_of(x);
        case 3: return 0.5f * x * (1.0f + tanh_of(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        case 4: {
            float q = 0.5f * erfc_of(fabs(x) * 0.7071067811865476f);
            return x * (x >= 0.0f ? 1.0f - q : q);
        }
        case 5: return x * sigmoid_of(1.702f * x);
        case 6: {
            float r = max(x, 0.0f);
            return r * r;
        }
        case 7: return n[0] * tanh_of(x / n[0]) * sigmoid_of(x);
        case 8: return x * sigmoid_of(n[0] * x);
        case 9: {
            float ap = softplus_of(n[0]), an = n[2] + softplus_of(n[1]);
            return x > 0.0f ? ap * x * x + n[2] * x : (expm1_of(min(x, n[3])) - x) * an + n[2] * x;
        }
        case 10: return gq_bf(gq_round(x));
        case 11: return e4m3_of(x);
        default: return x;
    }
}

// out[i] = s F(a) with b[i] (`with`: 0 alone, 1 times it, 2 plus it), a = a[(i / each) % of], for i < n: a value of `a` may stand for a run of them, and its
// values may begin again (a gate a head, a weight a channel, a bias). `up` is what b goes through before its product: 1 situ's cap, l tanh(b / l) with l
// num[1], 2 one added. Where `halves` is not 0 both come from a, rows of two halves of that many values: the first half is a, the second b. `limit` holds a
// gated pair to `most`: 1 the gate to at most it before its activation, 2 the activated gate; b to within it both ways. Groups (ceil(n / 32)).
struct MapP { uint n, f, with, each, of, up, limit, halves; float s, most; float num[4]; };
kernel void kind_map(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* out [[buffer(2)]],
                     constant MapP& p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i >= p.n) return;
    ulong half_at = p.halves != 0 ? (ulong)(i / p.halves) * 2 * p.halves + i % p.halves : 0;
    float x = p.halves != 0 ? a[half_at] : a[(i / p.each) % p.of];
    if (p.limit == 1) x = min(x, p.most);
    float v = activation(p.f, x, p.num);
    if (p.limit == 2) v = min(v, p.most);
    if (p.with != 0) {
        float u = p.halves != 0 ? a[half_at + p.halves] : b[i];
        if (p.limit != 0) u = clamp(u, -p.most, p.most);
        if (p.up == 1) u = p.num[1] * tanh_of(u / p.num[1]);
        if (p.up == 2) u += 1.0f;
        v = p.with == 1 ? v * u : v + u;
    }
    out[i] = p.s * v;
}

// out[i] = a[i % of] p[i] + b[i % of] q[i] for i < n: a residual rule's two factors, each one value or a channel's own. Groups (ceil(n / 32)).
kernel void kind_mix(device const float* a [[buffer(0)]], device const float* p [[buffer(1)]], device const float* b [[buffer(2)]],
                     device const float* q [[buffer(3)]], device float* out [[buffer(4)]], constant uint& n [[buffer(5)]], constant uint& of [[buffer(6)]],
                     uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i < n) out[i] = a[i % of] * p[i] + b[i % of] * q[i];
}

// Columns `at` to `at` + W of each of R rows of x [R, S] into the columns from `to` on of out [R, S2] (`plus`: added to what is there). Groups (ceil(R W / 32)).
struct PartP { uint rows, wide, stride, at, into, to, plus; };
kernel void kind_part(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], constant PartP& p [[buffer(2)]],
                      uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i >= p.rows * p.wide) return;
    device float* to = out + (ulong)(i / p.wide) * p.into + p.to + i % p.wide;
    float v = x[(ulong)(i / p.wide) * p.stride + p.at + i % p.wide];
    *to = p.plus != 0 ? *to + v : v;
}

// Every norm of a row of D values of x into y (in place where they are one buffer), by its kind: 0 RMS, 1 L2 (the sum's root in the mean's place), 2 LayerNorm
// (the mean taken away first), 3 none, 4 the row no longer than `eps` (times min(1, eps / (its length + 1e-6))), 5 RMS with eps outside the root; its weight by `mode`: 0 none, 1 times w, 2 times 1 + w, 3 the input times 1 + w before the norm; `bias`: plus b.
// `many` rows of a token's lie end to end from the start of its own `stride` values; row j of a token has the weights (and biases) of row j % cycle.
// Groups (tokens many).
struct NormP { uint D, kind, mode, bias, many, stride, cycle; float eps; };
kernel void kind_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* b [[buffer(2)]],
                      device float* y [[buffer(3)]], constant NormP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                      uint l [[thread_index_in_simdgroup]]) {
    ulong at = (ulong)(g.x / p.many) * p.stride + (g.x % p.many) * p.D;
    device const float* from = x + at;
    device float* to = y + at;
    uint row = g.x % p.many % p.cycle;
    device const float* own = w + (ulong)row * p.D;
    device const float* plus = b + (ulong)row * p.D;
    float mean = 0.0f, r = 1.0f;
    if (p.kind == 2) {
        for (uint i = l; i < p.D; i += 32) mean += p.mode == 3 ? from[i] * (1.0f + own[i]) : from[i];
        mean = simd_sum(mean) / float(p.D);
    }
    if (p.kind != 3) {
        float s = 0.0f;
        for (uint i = l; i < p.D; i += 32) {
            float v = (p.mode == 3 ? from[i] * (1.0f + own[i]) : from[i]) - mean;
            s = fma(v, v, s);
        }
        s = simd_sum(s);
        r = p.kind == 4 ? min(1.0f, p.eps / (sqrt(s) + 1e-6f)) : 1.0f / sqrt((p.kind == 1 ? s : s / float(p.D)) + p.eps);
        if (p.kind == 5) r = 1.0f / (sqrt(s / float(p.D)) + p.eps);
    }
    for (uint i = l; i < p.D; i += 32) {
        float v = ((p.mode == 3 ? from[i] * (1.0f + own[i]) : from[i]) - mean) * r;
        if (p.mode == 1) v *= own[i];
        if (p.mode == 2) v *= 1.0f + own[i];
        to[i] = p.bias != 0 ? v + plus[i] : v;
    }
}

// The causal convolution of each of C channels over T tokens of one sequence: y[t, c] = F(bias[c] + sum_j w[c, j] x[t - (K - 1 - j) L, c]), the taps oldest
// first and L tokens apart, plus x[t, c] over `by` where `residual`; the inputs before the run's first token are the sequence's last (K - 1) L, `from`
// [C, (K - 1) L] oldest first (`fresh`: its first tokens, before which there is none). F: 0 none, 2 SiLU. `heads` not 0: each token has taps of its own beside w, own [T, heads, K] the
// latest first, one for each of the C / heads channels of a head. Groups (ceil(C / 32), T).
struct ConvP { uint C, K, T, fresh, act, bias, residual, heads, L; float by; };
kernel void kind_conv(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const float* bias [[buffer(2)]],
                      device const float* from [[buffer(3)]], device float* y [[buffer(4)]], constant ConvP& p [[buffer(5)]],
                      device const float* own [[buffer(6)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint c = g.x * 32 + l, t = g.y, h = (p.K - 1) * p.L;
    if (c >= p.C) return;
    if (p.heads != 0) own += ((ulong)t * p.heads + c / (p.C / p.heads)) * p.K;
    float a = p.bias != 0 ? bias[c] : 0.0f;
    for (uint j = 0; j < p.K; j++) {
        uint back = (p.K - 1 - j) * p.L;
        float v = t >= back ? x[(ulong)(t - back) * p.C + c] : (p.fresh != 0 ? 0.0f : from[(ulong)c * h + h + t - back]);
        a += (p.heads != 0 ? w[(ulong)c * p.K + j] + own[p.K - 1 - j] : w[(ulong)c * p.K + j]) * v;
    }
    if (p.act == 2) a = a * sigmoid_of(a);
    y[(ulong)t * p.C + c] = p.residual != 0 ? (a + x[(ulong)t * p.C + c]) / p.by : a;
}

// The state `kind_conv`'s run leaves: each channel's last (K - 1) L inputs, oldest first, `to` [C, (K - 1) L], from the run's and, where it is shorter, the state
// before it. Groups (ceil(C / 32)).
kernel void kind_conv_keep(device const float* x [[buffer(0)]], device const float* from [[buffer(1)]], device float* to [[buffer(2)]],
                           constant ConvP& p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint c = g.x * 32 + l, h = (p.K - 1) * p.L;
    if (c >= p.C) return;
    for (uint i = 0; i < h; i++)
        to[(ulong)c * h + i] = p.T + i >= h ? x[(ulong)(p.T + i - h) * p.C + c] : (p.fresh != 0 ? 0.0f : from[(ulong)c * h + p.T + i]);
}

// The factor a linear attention's state is multiplied by, for `n` values of its decay product d (rows of `row` values, `each` of them a value head's):
// exp(g), g = -exp(a_log) softplus(d + dt), or where `bounded` bound sigmoid(exp(a_log) (d + dt)); a_log a value a head, dt a value a value of the row.
// Groups (ceil(n / 32)).
struct DecayP { uint n, row, each, bounded; float bound; };
kernel void kind_decay(device const float* d [[buffer(0)]], device const float* a_log [[buffer(1)]], device const float* dt [[buffer(2)]],
                       device float* out [[buffer(3)]], constant DecayP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                       uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i >= p.n) return;
    uint c = i % p.row;
    float a = exp(a_log[c / p.each]), x = d[i] + dt[c];
    out[i] = exp(p.bounded != 0 ? p.bound * sigmoid_of(a * x) : -a * softplus_of(x));
}

// The delta rule of a linear attention over T tokens of one sequence. A token of value head h (of key head h kh / vh): the state S [dk, dv] of the head times the
// token's factor f (one a head, or one a key channel where `per`), u = beta (v - S^T k), S += k u^T, and out = S^T q. x [T, 2 kh dk + vh dv]: the queries and
// keys at length one, then the values; q times `scale`. from, to [vh, dk, dv]: the state before the run and after it (`fresh`: zeros before). A lane has a
// column of S, which no other column's sums read. Groups (ceil(dv / 32), vh).
struct DeltaP { uint kh, vh, dk, dv, T, per, fresh; float scale; };
kernel void kind_delta(device const float* x [[buffer(0)]], device const float* beta [[buffer(1)]], device const float* f [[buffer(2)]],
                       device const float* from [[buffer(3)]], device float* to [[buffer(4)]], device float* out [[buffer(5)]],
                       constant DeltaP& p [[buffer(6)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint j = g.x * 32 + l, h = g.y, dk = p.dk, dv = p.dv;
    if (j >= dv) return;
    uint key = h / (p.vh / p.kh) * dk, wide = 2 * p.kh * dk + p.vh * dv;
    device float* s = to + (ulong)h * dk * dv + j;
    device const float* s0 = from + (ulong)h * dk * dv + j;
    for (uint i = 0; i < dk; i++) s[i * dv] = p.fresh != 0 ? 0.0f : s0[i * dv];
    for (uint t = 0; t < p.T; t++) {
        device const float* q = x + (ulong)t * wide + key;
        device const float* k = q + p.kh * dk;
        float v = x[(ulong)t * wide + 2 * p.kh * dk + h * dv + j];
        device const float* fs = f + (ulong)t * p.vh * (p.per != 0 ? dk : 1) + h * (p.per != 0 ? dk : 1);
        float a = 0.0f;
        for (uint i = 0; i < dk; i++) {
            float e = s[i * dv] * fs[p.per != 0 ? i : 0];
            s[i * dv] = e;
            a += e * k[i];
        }
        float u = beta[(ulong)t * p.vh + h] * (v - a), o = 0.0f;
        for (uint i = 0; i < dk; i++) {
            float e = s[i * dv] + k[i] * u;
            s[i * dv] = e;
            o += e * (q[i] * p.scale);
        }
        out[((ulong)t * p.vh + h) * dv + j] = o;
    }
}

// Mamba-2's scan over T tokens of one sequence. A channel c of head h (of group h G / H) has a state of N values: each times exp(-exp(a_log) dt), plus dt x B;
// y = sum_n state C + d x, dt = softplus(the token's dt of the head + dt_bias). x [T, W + 2 G N]: the scan's inputs of W = H head_dim channels, then
// the groups' B, then their C, a state's width each. from, to [W, N] (`fresh`: zeros before the run). Groups (W): a lane has every 32nd value of the state.
struct MambaP { uint H, pd, N, G, T, fresh; };
kernel void kind_mamba(device const float* x [[buffer(0)]], device const float* dtr [[buffer(1)]], device const float* dt_bias [[buffer(2)]],
                       device const float* a_log [[buffer(3)]], device const float* d [[buffer(4)]], device const float* from [[buffer(5)]],
                       device float* to [[buffer(6)]], device float* y [[buffer(7)]], constant MambaP& p [[buffer(8)]],
                       uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint c = g.x, h = c / p.pd, grp = h / (p.H / p.G), W = p.H * p.pd, wide = W + 2 * p.G * p.N;
    device float* s = to + (ulong)c * p.N;
    device const float* s0 = from + (ulong)c * p.N;
    for (uint n = l; n < p.N; n += 32) s[n] = p.fresh != 0 ? 0.0f : s0[n];
    float decay = -exp(a_log[h]);
    for (uint t = 0; t < p.T; t++) {
        device const float* row = x + (ulong)t * wide;
        device const float* B = row + W + grp * p.N;
        device const float* C = row + W + (p.G + grp) * p.N;
        float dt = softplus_of(dtr[(ulong)t * p.H + h] + dt_bias[h]), da = exp(decay * dt), fed = dt * row[c], a = 0.0f;
        for (uint n = l; n < p.N; n += 32) {
            float e = s[n] * da + fed * B[n];
            s[n] = e;
            a += e * C[n];
        }
        a = simd_sum(a);
        if (l == 0) y[(ulong)t * W + c] = a + d[h] * row[c];
    }
}

// A router's choice of experts for a token and their weights, of the forms `moe_route` (moe.metal) does not take. logits [T, routers E]: an expert's score is the
// sum of each router's, the logit times `factor` put through `score`: 0 a softmax over the router's experts, 1 a sigmoid, 2 the logit itself (the chosen
// ones' softmax then weighs them), 3 the root of its softplus. Its rank is the score plus bias, or the scaled logit plus it (`on_logits`). With `groups`, of
// equal runs of experts, the `keep` with the largest sums of their two best ranks stay; the others' experts rank last, or at 0 (`zero`). The `topk`
// largest ranks are chosen, the smaller expert first among equals, each weighed by its score, over the chosen ones' sum where `renorm`, times `scale` and
// `each`, a factor an expert; the weight then a bf16 where `rounded`. ids [T, topk], w [T, topk]; bias, each [E] where `with_bias`, `with_each`; `alone`, list,
// runs: as `moe_route`'s. `sink`: so many experts more that every token takes, whose logits follow the others': each weighed by its logit's sigmoid, over the
// sum of the chosen ones' and theirs where `renorm`, times `scale`; all [T, sink] their numbers from 0, theirs [T, sink] their weights. Groups (T): a lane has
// the experts l, l + 32, .. (E at most 4,096, topk and sink at most 32, at most 64 groups).
// `table` not 0: the experts of a token are those of its row of table [`table`, topk], whatever they rank.
struct RouteP { uint E, topk, score, routers, renorm, groups, keep, zero, on_logits, rounded, with_bias, with_each, alone, sink, table; float factor, scale; };
kernel void kind_route(device const float* logits [[buffer(0)]], device uint* ids [[buffer(1)]], device float* w [[buffer(2)]],
                       device const float* bias [[buffer(3)]], device const float* each [[buffer(4)]], constant RouteP& p [[buffer(5)]],
                       device uint* list [[buffer(6)]], device packed_uint3* runs [[buffer(7)]], device uint* all [[buffer(8)]],
                       device float* theirs [[buffer(9)]], device const uint* token [[buffer(10)]],
                       device const uint* table [[buffer(11)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint E = p.E, own = l < E ? (E - 1 - l) / 32 + 1 : 0, taken[4] = {0, 0, 0, 0};
    device const float* z = logits + (ulong)g.x * (p.routers * E + p.sink);
    float s[128], r[128], wt[32];
    for (uint i = 0; i < own; i++) s[i] = 0.0f;
    for (uint k = 0; k < p.routers; k++) {
        float t[128], over = 1.0f, most = 0.0f;
        for (uint i = 0; i < own; i++) t[i] = z[(ulong)k * E + 32 * i + l] * p.factor;
        if (p.score == 0) {
            most = -INFINITY;
            for (uint i = 0; i < own; i++) most = max(most, t[i]);
            most = simd_max(most);
            over = 0.0f;
            for (uint i = 0; i < own; i++) over += t[i] = exp(t[i] - most);
            over = simd_sum(over);
        }
        for (uint i = 0; i < own; i++) {
            if (p.score == 0) t[i] /= over;
            if (p.score == 1) t[i] = sigmoid_of(t[i]);
            if (p.score == 3) t[i] = sqrt(softplus_of(t[i]));
            s[i] += t[i];
        }
    }
    for (uint i = 0; i < own; i++) r[i] = (p.on_logits != 0 ? z[32 * i + l] * p.factor : s[i]) + (p.with_bias != 0 ? bias[32 * i + l] : 0.0f);
    if (p.groups != 0) {
        uint per = E / p.groups;
        float sums[64];
        for (uint q = 0; q < p.groups; q++) {
            // (the group's best, the lane that has it, and the best without it)
            float a = -INFINITY, b = -INFINITY;
            for (uint i = 0; i < own; i++)
                if ((32 * i + l) / per == q) {
                    b = max(b, min(a, r[i]));
                    a = max(a, r[i]);
                }
            float one = simd_max(a);
            uint has = simd_min(a == one ? l : 32u);
            float two = simd_max(l == has ? b : a);
            sums[q] = per > 1 ? one + two : one;
        }
        // (a group stays where fewer than `keep` others come before it: those of a larger sum, or of the same and a smaller place)
        for (uint i = 0; i < own; i++) {
            uint q = (32 * i + l) / per, before = 0;
            for (uint o = 0; o < p.groups; o++) before += sums[o] > sums[q] || (sums[o] == sums[q] && o < q) ? 1 : 0;
            if (before >= p.keep) r[i] = p.zero != 0 ? 0.0f : -INFINITY;
        }
    }
    device uint* id = ids + (ulong)g.x * p.topk;
    for (uint k = 0; k < p.topk; k++) {
        uint mine = E;
        float bv = -INFINITY;
        for (uint i = 0; i < own; i++)
            if (!(taken[i / 32] >> (i % 32) & 1) && (mine == E || r[i] > bv)) {
                mine = 32 * i + l;
                bv = r[i];
            }
        float most = simd_max(bv);
        uint best = simd_min(mine < E && bv == most ? mine : E);
        // (no rank left that is a number: the smallest expert left, as in `moe_route`)
        if (best >= E) best = min(simd_min(mine), E - 1);
        if (p.table != 0) best = min(table[(ulong)min(token[g.x], p.table - 1) * p.topk + k], E - 1);
        if (best % 32 == l) taken[best / 1024] |= 1u << (best / 32 % 32);
        wt[k] = simd_max(best % 32 == l ? s[best / 32] : -INFINITY);
        if (l == 0) id[k] = best;
        if (l == 0 && p.alone != 0) {
            list[k] = k;
            runs[k] = packed_uint3(best, k, 1);
        }
    }
    if (l != 0) return;
    device float* to = w + (ulong)g.x * p.topk;
    if (p.score == 2)
        for (uint k = p.topk; k-- > 0;) wt[k] = exp(wt[k] - wt[0]);
    float sum = 0.0f;
    for (uint k = 0; k < p.topk; k++) sum += wt[k];
    float every[32];
    for (uint k = 0; k < p.sink; k++) sum += every[k] = sigmoid_of(z[E + k]);
    bool div = p.renorm != 0 || p.score == 2;
    for (uint k = 0; k < p.sink; k++) {
        all[(ulong)g.x * p.sink + k] = k;
        theirs[(ulong)g.x * p.sink + k] = (div ? every[k] / (sum + 1e-20f) : every[k]) * p.scale;
    }
    for (uint k = 0; k < p.topk; k++) {
        float v = (div ? wt[k] / (sum + (p.score == 2 ? 0.0f : 1e-20f)) : wt[k]) * p.scale;
        if (p.with_each != 0) v *= each[id[k]];
        to[k] = p.rounded != 0 ? gq_bf(gq_round(v)) : v;
    }
}

// y [P, D] = each row the RMS norm of itself times the row ids[i] of w [E, D]: an expert's output normed by a weight of its own; zeros for an expert past the
// last. Groups (P).
kernel void kind_norm_of(device float* y [[buffer(0)]], device const float* w [[buffer(1)]], device const uint* ids [[buffer(2)]],
                         constant uint& D [[buffer(3)]], constant uint& E [[buffer(4)]], constant float& eps [[buffer(5)]],
                         uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device float* row = y + (ulong)g.x * D;
    uint e = ids[g.x];
    float s = 0.0f;
    for (uint i = l; i < D; i += 32) s = fma(row[i], row[i], s);
    float r = 1.0f / sqrt(simd_sum(s) / float(D) + eps);
    for (uint i = l; i < D; i += 32) row[i] = e < E ? row[i] * r * w[(ulong)e * D + i] : 0.0f;
}

// o [T, D] plus x [T, D] times the weights w [T, topk] of the experts chosen that are the identity, those from E on. Groups (ceil(D / 32), T).
kernel void kind_itself(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device const uint* ids [[buffer(2)]],
                        device float* o [[buffer(3)]], constant uint& D [[buffer(4)]], constant uint& topk [[buffer(5)]], constant uint& E [[buffer(6)]],
                        uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint d = g.x * 32 + l, t = g.y;
    if (d >= D) return;
    float a = 0.0f;
    for (uint j = 0; j < topk; j++) a += ids[(ulong)t * topk + j] >= E ? w[(ulong)t * topk + j] : 0.0f;
    o[(ulong)t * D + d] += a * x[(ulong)t * D + d];
}
