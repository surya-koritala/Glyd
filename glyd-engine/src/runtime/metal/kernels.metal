// The Metal backend's kernels (src/runtime/metal): compiled from this source when the GPU is opened (gpu.rs). The plain ones: every kernel is one
// SIMD group of 32 threads a group, activations and sums in f32, weights read as the release stores them (bf16, else f32). Where a step's time is spent,
// products.metal and attention.metal have the kernels made for speed.
#include <metal_stdlib>
using namespace metal;

// A stored weight as f32, exact: a bf16 value (its 16 bits), or an f32 one. The kernels over a dense matrix are written once for both (`Weight` the
// stored type) and named for each.
inline float weight(ushort h) { return as_type<float>(uint(h) << 16); }
inline float weight(float v) { return v; }

// y[t, n] = sum_k x[t, k] w[n, k]: x [T, K] f32, w [N, K], y [T, N] f32. Groups (N, T): one SIMD group a value, its lanes over k.
template <typename Weight>
kernel void matmul(device const float* x [[buffer(0)]], device const Weight* w [[buffer(1)]], device float* y [[buffer(2)]],
                   constant uint& K [[buffer(3)]], constant uint& N [[buffer(4)]],
                   uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const float* xr = x + (ulong)g.y * K;
    device const Weight* wr = w + (ulong)g.x * K;
    float s = 0.0f;
    for (uint k = l; k < K; k += 32) s = fma(xr[k], weight(wr[k]), s);
    s = simd_sum(s);
    if (l == 0) y[(ulong)g.y * N + g.x] = s;
}
template [[host_name("matmul_bf16")]] kernel decltype(matmul<ushort>) matmul<ushort>;
template [[host_name("matmul_f32")]] kernel decltype(matmul<float>) matmul<float>;

// The experts' gather over a stack of E experts' [O, K] matrices end to end: y[j, o] = sum_k x[j / topk, k] W_e[o, k] for each pair j (a token and one
// of its `topk` experts, e = ids[j]), y [pairs, O]. An expert past the last (ids are a router's output) gives zeros and reads no weight. Groups (O, pairs).
template <typename Weight>
kernel void gather(device const float* x [[buffer(0)]], device const Weight* w [[buffer(1)]], device float* y [[buffer(2)]],
                   device const uint* ids [[buffer(3)]], constant uint& K [[buffer(4)]], constant uint& O [[buffer(5)]], constant uint& E [[buffer(6)]],
                   constant uint& topk [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint e = ids[g.y];
    device const float* xr = x + (ulong)(g.y / topk) * K;
    float s = 0.0f;
    if (e < E) {
        device const Weight* wr = w + ((ulong)e * O + g.x) * K;
        for (uint k = l; k < K; k += 32) s = fma(xr[k], weight(wr[k]), s);
    }
    s = simd_sum(s);
    if (l == 0) y[(ulong)g.y * O + g.x] = s;
}
template [[host_name("gather_bf16")]] kernel decltype(gather<ushort>) gather<ushort>;
template [[host_name("gather_f32")]] kernel decltype(gather<float>) gather<float>;

// The embedding's rows of T tokens: x[t, k] = w[token[t], k] times `scale`, w [V, K] (a token past the last row reads the last: the host refuses it
// first). Groups (ceil(K / 32), T).
template <typename Weight>
kernel void embed(device const uint* token [[buffer(0)]], device const Weight* w [[buffer(1)]], device float* x [[buffer(2)]],
                  constant uint& K [[buffer(3)]], constant uint& V [[buffer(4)]], constant float& scale [[buffer(5)]],
                  uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint k = 32 * g.x + l;
    if (k < K) x[(ulong)g.y * K + k] = weight(w[(ulong)min(token[g.y], V - 1) * K + k]) * scale;
}
template [[host_name("embed_bf16")]] kernel decltype(embed<ushort>) embed<ushort>;
template [[host_name("embed_f32")]] kernel decltype(embed<float>) embed<float>;

// The most SIMD groups of a group of rms_norm.
constant uint NORM_PARTS = 8;

// The RMS norm of each row of D values of x into y (in place where they are one buffer): x / sqrt(mean(x^2) + eps), times w (mode 0), times 1 + w
// (mode 1), or as it is (mode 2). Groups (rows) of 1 to NORM_PARTS SIMD groups. A lane takes four values at a time and a SIMD group every (parts)-th 128 of
// them, so that a row is read in a few turns: one SIMD group alone, a value a lane, waits for the memory D / 32 times one after another, twice. The parts'
// sums are added in order; their number is the host's, by D alone, so a row's norm has the same bits whatever rows are beside it.
kernel void rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]],
                     constant uint& D [[buffer(3)]], constant float& eps [[buffer(4)]], constant uint& mode [[buffer(5)]],
                     uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]], uint part [[simdgroup_index_in_threadgroup]],
                     uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup float sums[NORM_PARTS];
    if (parts > NORM_PARTS) return;
    device const float* from = x + (ulong)g.x * D;
    device float* to = y + (ulong)g.x * D;
    device const packed_float4* from4 = (device const packed_float4*)from;
    device const packed_float4* w4 = (device const packed_float4*)w;
    device packed_float4* to4 = (device packed_float4*)to;
    // (the values after the last four, where D is no multiple of 4: a lane of the first part each)
    uint fours = D / 4, rest = 4 * fours + l;
    bool more = part == 0 && rest < D;
    float4 four = 0.0f;
    for (uint i = 32 * part + l; i < fours; i += 32 * parts) {
        float4 v = from4[i];
        four = fma(v, v, four);
    }
    float s = four[0] + four[1] + four[2] + four[3];
    if (more) s = fma(from[rest], from[rest], s);
    s = simd_sum(s);
    if (l == 0) sums[part] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float all = 0.0f;
    for (uint p = 0; p < parts; p++) all += sums[p];
    float r = fast::rsqrt(all / float(D) + eps);
    for (uint i = 32 * part + l; i < fours; i += 32 * parts) {
        float4 v = float4(from4[i]) * r;
        to4[i] = mode == 0 ? v * float4(w4[i]) : (mode == 1 ? v * (1.0f + float4(w4[i])) : v);
    }
    if (more) {
        float v = from[rest] * r;
        to[rest] = mode == 0 ? v * w[rest] : (mode == 1 ? v * (1.0f + w[rest]) : v);
    }
}

// out[i] = silu(g[i]) u[i] for i < n. Groups (ceil(n / 32)).
kernel void silu_mul(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* out [[buffer(2)]],
                     constant uint& n [[buffer(3)]], uint3 grp [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = grp.x * 32 + l;
    if (i < n) {
        float a = g[i];
        out[i] = a / (1.0f + fast::exp(-a)) * u[i];
    }
}

// x[i] += s o[i] for i < n. Groups (ceil(n / 32)).
kernel void add_scaled(device float* x [[buffer(0)]], device const float* o [[buffer(1)]], constant uint& n [[buffer(2)]],
                       constant float& s [[buffer(3)]], uint3 grp [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = grp.x * 32 + l;
    if (i < n) x[i] = fma(s, o[i], x[i]);
}

// The rotary turn of every head of every token in place: x [T, H, hd], the first `dim` values of a head turned to its token's position pos[t] by the
// angles pos inv[i] (inv [dim / 2]), cos and sin in f32 times `af`; pairs (i, i + dim / 2) (style 0, transformers' rotate_half) or (2i, 2i + 1)
// (style 1); style 2 and 3 the same with cos and sin rounded to bf16. Groups (H, T).
kernel void rope(device float* x [[buffer(0)]], device const uint* pos [[buffer(1)]], device const float* inv [[buffer(2)]],
                 constant uint& H [[buffer(3)]], constant uint& hd [[buffer(4)]], constant uint& dim [[buffer(5)]], constant uint& style [[buffer(6)]],
                 constant float& af [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device float* r = x + ((ulong)g.y * H + g.x) * hd;
    float p = float(pos[g.y]);
    uint half_ = dim / 2;
    for (uint i = l; i < half_; i += 32) {
        float a = p * inv[i];
        float c = precise::cos(a) * af, s = precise::sin(a) * af;
        if ((style & 2) != 0) {
            c = float(bfloat(c));
            s = float(bfloat(s));
        }
        uint i1 = (style & 1) == 0 ? i : 2 * i, i2 = (style & 1) == 0 ? i + half_ : 2 * i + 1;
        float x1 = r[i1], x2 = r[i2];
        r[i1] = x1 * c - x2 * s;
        r[i2] = x2 * c + x1 * s;
    }
}

// `rope` for a sequence with pictures: angle i turns by one of the three positions of the token's place pos[t] of the sequence, turns [context, 3] at
// axis[i] (axis [dim / 2]: 0 the time, 1 the row, 2 the column; a picture's may be below 0). Groups (H, T).
kernel void rope_three(device float* x [[buffer(0)]], device const uint* pos [[buffer(1)]], device const float* inv [[buffer(2)]],
                       constant uint& H [[buffer(3)]], constant uint& hd [[buffer(4)]], constant uint& dim [[buffer(5)]], constant uint& style [[buffer(6)]],
                       constant float& af [[buffer(7)]], device const int* turns [[buffer(8)]], device const uint* axis [[buffer(9)]],
                       uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device float* r = x + ((ulong)g.y * H + g.x) * hd;
    device const int* at = turns + (ulong)pos[g.y] * 3;
    uint half_ = dim / 2;
    for (uint i = l; i < half_; i += 32) {
        float a = float(at[axis[i]]) * inv[i];
        float c = precise::cos(a) * af, s = precise::sin(a) * af;
        if ((style & 2) != 0) {
            c = float(bfloat(c));
            s = float(bfloat(s));
        }
        uint i1 = (style & 1) == 0 ? i : 2 * i, i2 = (style & 1) == 0 ? i + half_ : 2 * i + 1;
        float x1 = r[i1], x2 = r[i2];
        r[i1] = x1 * c - x2 * s;
        r[i2] = x2 * c + x1 * s;
    }
}

// Rows of W values of src [T, W] into the cache [ctx, W] at their tokens' positions pos[t], each value rounded once to the nearest bf16 (ties to even), as
// an NVIDIA GPU's cache holds them: half the bytes to keep and to read. A position at or past ctx writes nothing (the host
// refuses it first: this holds the cache's bound whatever the buffer holds when the pass runs). Groups (T).
kernel void kv_store(device const float* src [[buffer(0)]], device bfloat* cache [[buffer(1)]], device const uint* pos [[buffer(2)]],
                     constant uint& W [[buffer(3)]], constant uint& ctx [[buffer(4)]],
                     uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    if (pos[g.x] >= ctx) return;
    device const float* s = src + (ulong)g.x * W;
    device bfloat* d = cache + (ulong)pos[g.x] * W;
    for (uint i = l; i < W; i += 32) d[i] = bfloat(s[i]);
}

// The tokens of a batch that an earlier pass chose: token[i] = chosen[after[i]] where after[i] is one of that pass's `rows` head rows; the others stay as the
// host wrote them. Groups of 32 of the batch's T tokens.
kernel void take_chosen(device uint* token [[buffer(0)]], device const uint* after [[buffer(1)]], device const uint* chosen [[buffer(2)]],
                        constant uint& T [[buffer(3)]], constant uint& rows [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i < T && after[i] < rows) token[i] = chosen[after[i]];
}

// The largest logit of each row of a head's products z [rows, width] over its first V entries, and the first entry that has it. A logit is the product, rounded
// to bf16 where `rounds` is 1 or 2, times `scale`, rounded again where it is 2; entries from..to are `masked`. Groups (rows) of up to 8 SIMD groups: each
// lane walks every (threads)-th entry, then the lanes and the SIMD groups agree.
kernel void largest(device const float* z [[buffer(0)]], device uint* chosen [[buffer(1)]], device float* logit [[buffer(2)]],
                    constant uint& width [[buffer(3)]], constant uint& V [[buffer(4)]], constant uint& rounds [[buffer(5)]],
                    constant float& scale [[buffer(6)]], constant uint& from [[buffer(7)]], constant uint& to [[buffer(8)]],
                    constant float& masked [[buffer(9)]], uint row [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                    uint l [[thread_index_in_simdgroup]], uint me [[simdgroup_index_in_threadgroup]], uint groups [[simdgroups_per_threadgroup]]) {
    threadgroup float tops[8];
    threadgroup uint firsts[8];
    device const float* r = z + (ulong)row * width;
    float top = -FLT_MAX;
    uint first = UINT_MAX;
    for (uint v = i; v < V; v += 32 * groups) {
        float x = rounds > 0 ? float(bfloat(r[v])) : r[v];
        x *= scale;
        if (rounds > 1) x = float(bfloat(x));
        if (v >= from && v < to) x = masked;
        if (x > top) {
            top = x;
            first = v;
        }
    }
    float most = simd_max(top);
    first = simd_min(top == most ? first : UINT_MAX);
    if (l == 0) {
        tops[me] = most;
        firsts[me] = first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i != 0) return;
    for (uint g = 1; g < groups; g++) {
        if (tops[g] > most || (tops[g] == most && firsts[g] < first)) {
            most = tops[g];
            first = firsts[g];
        }
    }
    chosen[row] = first < V ? first : 0;
    logit[row] = most;
}
