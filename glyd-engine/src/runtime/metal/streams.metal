// Several residual rows a token: streams side by side (T tokens of S rows of D values), which a block reads as one and gives its output back to, and the sums
// of a model's earlier layers, which a block reads as their mix. One SIMD group of 32 threads a group, f32 throughout. The kernels' numbers come in structs
// whose fields the launchers (streams.rs) write in this order.

// y[t] = by sum_s w[t, s] x[t, s], the first S rows (of D) of each token's `from` values of x, w one of `each` weights a token from the `at`th on (`plain`: every
// weight 1). Groups (ceil(D / 32), T).
struct IntoP { uint D, S, from, each, at, plain; float by; };
kernel void kind_into(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]], constant IntoP& p [[buffer(3)]],
                      uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i >= p.D) return;
    device const float* rows = x + (ulong)g.y * p.from + i;
    device const float* weights = w + (ulong)g.y * p.each + p.at;
    float a = 0.0f;
    for (uint s = 0; s < p.S; s++) a = fma(p.plain != 0 ? 1.0f : weights[s], rows[(ulong)s * p.D], a);
    y[(ulong)g.y * p.D + i] = a * p.by;
}

// x[t, k] = post[t, k] o[t] + sum_j comb[t, j, k] x[t, j] for each of S rows of D values, at most 16, post and comb the `post`th and the `comb`th of a token's
// `each` weights on (`mixed` 0: x[t, k] += post[t, k] o[t]). Groups (ceil(D / 32), T).
struct OntoP { uint D, S, each, post, comb, mixed; };
kernel void kind_onto(device float* x [[buffer(0)]], device const float* o [[buffer(1)]], device const float* w [[buffer(2)]], constant OntoP& p [[buffer(3)]],
                      uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i >= p.D) return;
    device float* rows = x + (ulong)g.y * p.S * p.D + i;
    device const float* weights = w + (ulong)g.y * p.each;
    float add = o[(ulong)g.y * p.D + i], old[16];
    for (uint s = 0; s < p.S; s++) old[s] = rows[(ulong)s * p.D];
    for (uint k = 0; k < p.S; k++) {
        float a = p.mixed != 0 ? 0.0f : old[k];
        if (p.mixed != 0) {
            for (uint j = 0; j < p.S; j++) a = fma(weights[p.comb + j * p.S + k], old[j], a);
        }
        rows[(ulong)k * p.D] = weights[p.post + k] * add + a;
    }
}

// The weights of S streams from their products z [T, n] (n = (2 + S) S, or 2 S where they keep `apart`): pre_i = sigmoid(z_i s_0 + b_i) + eps; post_i =
// `most` sigmoid(z_(S + i) s_1 + b_(S + i)), plus eps where apart; and the mixing, row j the softmax of z s_2 + b over k, plus eps, then `rounds` times its
// columns and (but after the last) its rows over their sums plus eps. w [T, n] = pre, post, mixing[j, k]. Groups (T).
struct WeighP { uint S, apart, rounds; float eps, most; };
kernel void kind_stream_weights(device const float* z [[buffer(0)]], device const float* base [[buffer(1)]], device const float* scale [[buffer(2)]],
                                device float* w [[buffer(3)]], constant WeighP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                                uint l [[thread_index_in_simdgroup]]) {
    if (l != 0) return;
    uint S = p.S, n = p.apart != 0 ? 2 * S : (2 + S) * S;
    device const float* in = z + (ulong)g.x * n;
    device float* out = w + (ulong)g.x * n;
    for (uint i = 0; i < S; i++) out[i] = sigmoid_of(in[i] * scale[0] + base[i]) + p.eps;
    for (uint i = S; i < 2 * S; i++) out[i] = p.most * sigmoid_of(in[i] * scale[1] + base[i]) + (p.apart != 0 ? p.eps : 0.0f);
    if (p.apart != 0) return;
    float c[16][16];
    for (uint j = 0; j < S; j++) {
        float top = LOWEST, sum = 0.0f;
        for (uint k = 0; k < S; k++) {
            c[j][k] = in[(2 + j) * S + k] * scale[2] + base[(2 + j) * S + k];
            top = max(top, c[j][k]);
        }
        for (uint k = 0; k < S; k++) {
            c[j][k] = exp(c[j][k] - top);
            sum += c[j][k];
        }
        for (uint k = 0; k < S; k++) c[j][k] = c[j][k] / sum + p.eps;
    }
    for (uint r = 0; r < max(p.rounds, 1u); r++) {
        for (uint j = 0; r > 0 && j < S; j++) {
            float sum = 0.0f;
            for (uint k = 0; k < S; k++) sum += c[j][k];
            for (uint k = 0; k < S; k++) c[j][k] /= sum + p.eps;
        }
        for (uint k = 0; k < S; k++) {
            float sum = 0.0f;
            for (uint j = 0; j < S; j++) sum += c[j][k];
            for (uint j = 0; j < S; j++) c[j][k] /= sum + p.eps;
        }
    }
    for (uint j = 0; j < S; j++) {
        for (uint k = 0; k < S; k++) out[(2 + j) * S + k] = c[j][k];
    }
}

// The weights of the first S of a token's rows x [T, room, D] (at most 1,024) by a query q [D]: the softmax over s of by (q . x_s) r_s, r_s = 1 / sqrt(mean
// x_s^2 + eps); times r_s where the rows are weighed `normed`. w [T, S]. Groups (T).
struct DepthP { uint D, S, room, normed; float eps, by; };
kernel void kind_depth(device const float* x [[buffer(0)]], device const float* q [[buffer(1)]], device float* w [[buffer(2)]], constant DepthP& p [[buffer(3)]],
                       uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    float mine[32], r[32], top = LOWEST;
    for (uint s = 0; s < p.S; s++) {
        device const float* row = x + ((ulong)g.x * p.room + s) * p.D;
        float squares = 0.0f, dots = 0.0f;
        for (uint i = l; i < p.D; i += 32) {
            squares = fma(row[i], row[i], squares);
            dots = fma(q[i], row[i], dots);
        }
        squares = simd_sum(squares);
        dots = simd_sum(dots);
        if (s % 32 == l) {
            r[s / 32] = 1.0f / sqrt(squares / float(p.D) + p.eps);
            mine[s / 32] = dots * r[s / 32] * p.by;
            top = max(top, mine[s / 32]);
        }
    }
    top = simd_max(top);
    float sum = 0.0f;
    for (uint s = l; s < p.S; s += 32) {
        mine[s / 32] = exp(mine[s / 32] - top);
        sum += mine[s / 32];
    }
    sum = simd_sum(sum);
    for (uint s = l; s < p.S; s += 32) w[(ulong)g.x * p.S + s] = mine[s / 32] / sum * (p.normed != 0 ? r[s / 32] : 1.0f);
}

// An n-gram memory's read: out [T, S D], stream s of a token the value v [T, D] times sigmoid(r(<k_s, q_s> / sqrt(D))), k and q [T, S D] the streams' keys and
// normed values, r(x) = sqrt(max(|x|, 1e-6)) with x's sign; at 0 it is 0 where `still`, else as of the smallest number over it. `scaled`: the gate plus a
// value's own scale [S, D]. Groups (S, T).
struct RecallP { uint D, S, still, scaled; };
kernel void kind_recall(device const float* k [[buffer(0)]], device const float* q [[buffer(1)]], device const float* v [[buffer(2)]],
                        device const float* scale [[buffer(3)]], device float* out [[buffer(4)]], constant RecallP& p [[buffer(5)]],
                        uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    ulong row = ((ulong)g.y * p.S + g.x) * p.D;
    float x = 0.0f;
    for (uint i = l; i < p.D; i += 32) x = fma(k[row + i], q[row + i], x);
    x = simd_sum(x) / sqrt(float(p.D));
    float gate = sigmoid_of(x == 0.0f && p.still != 0 ? 0.0f : sqrt(max(fabs(x), 1e-6f)) * (x < 0.0f ? -1.0f : 1.0f));
    for (uint i = l; i < p.D; i += 32) out[row + i] = (p.scaled != 0 ? gate + scale[g.x * p.D + i] : gate) * v[(ulong)g.y * p.D + i];
}
