// The kernels of a picture's tower beside those it shares with the text (products, norms, activations): rows picked and set side by side, a learned table's rows
// weighed together, a rotary by a row's own angles, attention of rows over a stretch of rows with no mask, a convolution over the picture's grid, and an expert's
// rows given back. One SIMD group of 32 threads a group, f32 throughout. Each kernel's numbers come in a struct whose fields the launchers (pictures.rs) write in
// this order.

// The mark of a place past the picture's edge in a list of rows: a row of zeros.
constant uint NO_ROW = 0xffffffffu;

// out [R, each W]: the `each` rows of x [.., W] that a row of `idx` [R, each] names, side by side (`woven` 0: value c of the k-th at k W + c) or channel by
// channel (1: at c each + k); NO_ROW a row of zeros. Groups (ceil(each W / 32), R).
struct PickRowsP { uint rows, wide, each, woven; };
kernel void picture_rows(device const float* x [[buffer(0)]], device const uint* idx [[buffer(1)]], device float* out [[buffer(2)]],
                         constant PickRowsP& p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = g.x * 32 + l;
    if (i >= p.each * p.wide) return;
    uint k = p.woven != 0 ? i % p.each : i / p.wide, c = p.woven != 0 ? i / p.each : i % p.wide;
    uint from = idx[(ulong)g.y * p.each + k];
    out[(ulong)g.y * p.each * p.wide + i] = from == NO_ROW ? 0.0f : x[(ulong)from * p.wide + c];
}

// out [R, W] = sum_k w[r, k] t[idx[r, k]], `each` rows of t [.., W] a row of out, their weights beside them (`plus`: added to what is there). Groups
// (ceil(W / 32), R).
struct TapsP { uint rows, wide, each, plus; };
kernel void picture_taps(device const float* t [[buffer(0)]], device const uint* idx [[buffer(1)]], device const float* w [[buffer(2)]],
                         device float* out [[buffer(3)]], constant TapsP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                         uint l [[thread_index_in_simdgroup]]) {
    uint c = g.x * 32 + l;
    if (c >= p.wide) return;
    float a = 0.0f;
    for (uint k = 0; k < p.each; k++) {
        ulong at = (ulong)g.y * p.each + k;
        a += t[(ulong)idx[at] * p.wide + c] * w[at];
    }
    device float* to = out + (ulong)g.y * p.wide + c;
    *to = p.plus != 0 ? *to + a : a;
}

// x [N, H, D] turned in place by each row's own angles, their cos and sin c and s [N, half]: the pair of angle j the values j and j + half of a head, or
// (`pairs`) 2 j and 2 j + 1; a head's values past 2 half stay. Groups (H, N).
struct TurnP { uint heads, hd, half_, pairs; };
kernel void picture_turn(device float* x [[buffer(0)]], device const float* c [[buffer(1)]], device const float* s [[buffer(2)]],
                         constant TurnP& p [[buffer(3)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device float* y = x + ((ulong)g.y * p.heads + g.x) * p.hd;
    for (uint j = l; j < p.half_; j += 32) {
        uint a = p.pairs != 0 ? 2 * j : j, b = p.pairs != 0 ? 2 * j + 1 : j + p.half_;
        float u = y[a], v = y[b], co = c[(ulong)g.y * p.half_ + j], si = s[(ulong)g.y * p.half_ + j];
        y[a] = u * co - v * si;
        y[b] = v * co + u * si;
    }
}

// out [N, H, D]: the attention of each row's queries q [N, H, D] over the keys and values k, v [.., KH, D] of the rows its `span` names (the first and how many),
// no mask: softmax(scale q . k) v, a key head for H / KH query heads. The keys are taken 32 at a time and the sums kept against the largest score so far.
// `side` S not 0: a row's stretch is a square of S x S rows, the row itself at place `at`[N] of it, and to the score of the key at row y and column x are added
// q . down[row - y + S - 1] and q . across[column - x + S - 1], `rel` [2, 2 S - 1, D] the learned rows down and then those across. Groups (H, N).
struct LookP { uint heads, kv, hd; float scale; uint side; };
constant uint LOOK_SIDE = 64;
kernel void picture_attend(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]], device const float* v [[buffer(2)]],
                           device const uint* span [[buffer(3)]], device float* out [[buffer(4)]], constant LookP& p [[buffer(5)]],
                           device const float* rel [[buffer(6)]], device const uint* at_ [[buffer(7)]],
                           uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    threadgroup float beside[2 * LOOK_SIDE];
    uint first = span[2 * g.y], n = span[2 * g.y + 1], kh = g.x / (p.heads / p.kv);
    device const float* qr = q + ((ulong)g.y * p.heads + g.x) * p.hd;
    if (p.side != 0) {
        uint own = at_[g.y], rows = 2 * p.side - 1;
        for (uint j = l; j < 2 * p.side; j += 32) {
            bool down = j < p.side;
            uint row = down ? own / p.side + p.side - 1 - j : rows + own % p.side + p.side - 1 - (j - p.side);
            float a = 0.0f;
            for (uint d = 0; d < p.hd; d++) a = fma(qr[d], rel[(ulong)row * p.hd + d], a);
            beside[j] = a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, sum = 0.0f, top = 0.0f;
    for (uint from = 0; from < n; from += 32) {
        uint i = from + l;
        bool in = i < n;
        ulong at = ((ulong)(first + min(i, n - 1)) * p.kv + kh) * p.hd;
        device const float* kr = k + at;
        device const float* vr = v + at;
        float s = 0.0f;
        for (uint d = 0; d < p.hd; d++) s = fma(qr[d], kr[d], s);
        s *= p.scale;
        if (p.side != 0 && in) s += beside[i / p.side] + beside[p.side + i % p.side];
        float now = simd_max(in ? s : -INFINITY);
        if (from != 0) now = max(now, top);
        float keep = from == 0 ? 0.0f : exp(top - now), w = in ? exp(s - now) : 0.0f;
        sum = sum * keep + simd_sum(w);
        for (uint d = 0; d < p.hd; d++) {
            float a = simd_sum(w * vr[d]);
            if (d % 32 == l) acc[d / 32] = acc[d / 32] * keep + a;
        }
        top = now;
    }
    device float* to = out + ((ulong)g.y * p.heads + g.x) * p.hd;
    for (uint d = l; d < p.hd; d += 32) to[d] = acc[d / 32] / sum;
}

// out [N, C] = sum_j taps[c, j] x[near[n, j], c]: a convolution a channel over the `each` neighbours of each row, NO_ROW one past the picture's edge. Groups
// (ceil(C / 32), N).
struct NearP { uint rows, wide, each; };
kernel void picture_conv(device const float* x [[buffer(0)]], device const float* taps [[buffer(1)]], device const uint* near [[buffer(2)]],
                         device float* out [[buffer(3)]], constant NearP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                         uint l [[thread_index_in_simdgroup]]) {
    uint c = g.x * 32 + l;
    if (c >= p.wide) return;
    float a = 0.0f;
    for (uint j = 0; j < p.each; j++) {
        uint from = near[(ulong)g.y * p.each + j];
        if (from != NO_ROW) a = fma(taps[(ulong)c * p.each + j], x[(ulong)from * p.wide + c], a);
    }
    out[(ulong)g.y * p.wide + c] = a;
}

// y[idx[r]] += w[r] x[r], rows of W values, no row of y named twice: an expert's output to the rows that chose it. Groups (ceil(W / 32), R).
struct GiveP { uint rows, wide; };
kernel void picture_give(device float* y [[buffer(0)]], device const float* x [[buffer(1)]], device const uint* idx [[buffer(2)]],
                         device const float* w [[buffer(3)]], constant GiveP& p [[buffer(4)]], uint3 g [[threadgroup_position_in_grid]],
                         uint l [[thread_index_in_simdgroup]]) {
    uint c = g.x * 32 + l;
    if (c >= p.wide) return;
    y[(ulong)idx[g.y] * p.wide + c] += w[g.y] * x[(ulong)g.y * p.wide + c];
}
