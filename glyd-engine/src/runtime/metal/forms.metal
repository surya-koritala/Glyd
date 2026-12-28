// Attention in the forms attention.metal's kernels do not take, and what is made for them: a score through a soft cap, with a bias by the distance or by the
// block its key is in, a sink a token's own, a window that keeps the prompt, values of any width (a latent attention's scores and its weighed latents); a
// matrix a head; the heads mixed with each other; the queries' factors by position. One SIMD group of 32 threads a group, f32 throughout. The kernels' numbers
// come in structs whose fields the launchers (forms.rs) write in this order. LOWEST and reads_from are attention.metal's, tanh_of kinds.metal's.

// Causal attention of T tokens of one sequence, a head and a token a group: out[t, h] = sum_j w_j values[j, head], w the softmax over the positions j that the
// token reads of s_j = `scale` (q[t, h] . keys[j, head]) + the block's addend, through `cap` tanh(s / cap) where `cap` is not 0, plus the relative bias: where
// `extent` is not 0, sum_i rel[t, h, i] table[i, r] for the distance r = p - j < extent, times the token's 1 + alpha ln(max(1, (p + 1) / floor)). The positions
// read: from p - W + 1 on (all where W is 0) and those before `prompt`; of them, where `lists` is not 0, those whose block (of `block` positions) has an addend
// over LOWEST in adds [T, lists, blocks] (a list for every head, or one a key head). `sink`: a score that attends to nothing, 1 a head's (sinks [H]), 2 a
// token's own (sinks [T, H]). keys [ctx, kw] and values [ctx, vw] of bf16: head's hd (vd, at most 1,024) values after those of the heads before it. The softmax
// is a running one over 32 positions at a time, a lane each. Groups (H, T).
struct AttendP { uint H, KV, hd, vd, kw, vw, ctx, W, prompt, sink, dim, extent, lists, block; float scale, cap, alpha, floor; };
kernel void kind_attend(device const float* q [[buffer(0)]], device const bfloat* keys [[buffer(1)]], device const bfloat* values [[buffer(2)]],
                        device float* out [[buffer(3)]], device const uint* pos [[buffer(4)]], device const float* sinks [[buffer(5)]],
                        device const float* rel [[buffer(6)]], device const float* table [[buffer(7)]], device const float* adds [[buffer(8)]],
                        constant AttendP& p [[buffer(9)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint h = g.x, t = g.y, head = h / (p.H / p.KV), at = min(pos[t], p.ctx - 1), tall = (p.vd + 31 - l) / 32;
    device const float* query = q + ((ulong)t * p.H + h) * p.hd;
    device const float* states = rel + ((ulong)t * p.H + h) * p.dim;
    device const float* add = adds + ((ulong)t * p.lists + (p.lists > 1 ? head : 0)) * ((p.ctx + p.block - 1) / p.block);
    float tau = p.extent != 0 ? 1.0f + p.alpha * log(max(1.0f, float(at + 1) / p.floor)) : 1.0f;
    float most = LOWEST, sum = 0.0f, mixed[32];
    for (uint k = 0; k < tall; k++) mixed[k] = 0.0f;
    if (p.sink != 0) {
        most = sinks[p.sink == 1 ? (ulong)h : (ulong)t * p.H + h];
        sum = 1.0f;
    }
    for (uint b = p.prompt != 0 ? 0 : reads_from(at, p.W); b <= at; b += 32) {
        uint j = min(b + l, at);
        bool seen = b + l <= at && (p.W == 0 || at - j < p.W || j < p.prompt);
        float plus = p.lists != 0 ? add[j / p.block] : 0.0f, z = 0.0f;
        seen = seen && plus > LOWEST;
        if (!simd_any(seen)) continue;
        if (seen) {
            device const bfloat* key = keys + (ulong)j * p.kw + head * p.hd;
            for (uint d = 0; d < p.hd; d++) z = fma(query[d], float(key[d]), z);
            z = z * p.scale + plus;
            if (p.cap != 0.0f) z = p.cap * tanh_of(z / p.cap);
            uint far = at - j;
            if (far < p.extent) {
                float near = 0.0f;
                for (uint i = 0; i < p.dim; i++) near = fma(states[i], table[(ulong)i * p.extent + far], near);
                z += near * tau;
            }
        }
        float now = max(most, simd_max(seen ? z : LOWEST)), before = exp(most - now), mine = seen ? exp(z - now) : 0.0f;
        sum = sum * before + simd_sum(mine);
        most = now;
        for (uint k = 0; k < tall; k++) mixed[k] *= before;
        for (uint i = 0; i < 32; i++) {
            float share = simd_shuffle(mine, i);
            if (share == 0.0f) continue;
            device const bfloat* value = values + (ulong)min(b + i, at) * p.vw + head * p.vd + l;
            for (uint k = 0; k < tall; k++) mixed[k] = fma(share, float(value[32 * k]), mixed[k]);
        }
    }
    device float* to = out + ((ulong)t * p.H + h) * p.vd + l;
    for (uint k = 0; k < tall; k++) to[32 * k] = mixed[k] / sum;
}

// Each head's own matrix: M_h the rows h `rows` + `at` to + R of w [H rows, K] (bf16, or f32 where `wide`). y[t, h] = M_h x[t, h] (R values of K), or where
// `turned` y[t, h] = M_h^T x[t, h] (K values of R); a head's input `xw` values after the head's before it, its output `yw`. Groups (ceil(values out / 32), H, T).
struct HeadsP { uint H, rows, at, R, K, turned, wide, xw, yw; };
kernel void kind_heads(device const float* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device const float* wide [[buffer(2)]],
                       device float* y [[buffer(3)]], constant HeadsP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                       uint l [[thread_index_in_simdgroup]]) {
    uint o = g.x * 32 + l, h = g.y, n = p.turned != 0 ? p.R : p.K;
    if (o >= (p.turned != 0 ? p.K : p.R)) return;
    ulong first = ((ulong)h * p.rows + p.at) * p.K + (p.turned != 0 ? (ulong)o : (ulong)o * p.K), step = p.turned != 0 ? p.K : 1;
    device const float* from = x + ((ulong)g.z * p.H + h) * p.xw;
    float a = 0.0f;
    for (uint i = 0; i < n; i++) a = fma(from[i], p.wide != 0 ? wide[first + i * step] : float(w[first + i * step]), a);
    y[((ulong)g.z * p.H + h) * p.yw + o] = a;
}

// y [T, H, D]: channel c of head h = sum_g m[h, g] x[t, g, c], m [H, H]: the heads' outputs mixed with each other. Groups (ceil(H D / 32), T).
kernel void kind_mix_heads(device const float* x [[buffer(0)]], device const float* m [[buffer(1)]], device float* y [[buffer(2)]],
                           constant uint& H [[buffer(3)]], constant uint& D [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                           uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l, h = i / D, c = i % D;
    if (i >= H * D) return;
    device const float* from = x + (ulong)g.y * H * D + c;
    float a = 0.0f;
    for (uint k = 0; k < H; k++) a = fma(m[h * H + k], from[k * D], a);
    y[(ulong)g.y * H * D + i] = a;
}

// x [T, H, hd] times the factor of its token's position p, by `form`: 0 (1 + (p + 1) / a)^b; 1 1 + a ln(max(1, (p + 1) / b)); 2 a head's own s[h] ln(p + 1) +
// s[H + h]. Groups (ceil(H hd / 32), T).
struct ByPosP { uint H, hd, form; float a, b; };
kernel void kind_by_pos(device float* x [[buffer(0)]], device const uint* pos [[buffer(1)]], device const float* s [[buffer(2)]],
                        constant ByPosP& p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i >= p.H * p.hd) return;
    float n = float(pos[g.y] + 1), f;
    if (p.form == 0) f = exp(p.b * log1p_of(n / p.a));
    else if (p.form == 1) f = 1.0f + p.a * log(max(1.0f, n / p.b));
    else f = s[i / p.hd] * log(n) + s[p.H + i / p.hd];
    x[(ulong)g.y * p.H * p.hd + i] *= f;
}
