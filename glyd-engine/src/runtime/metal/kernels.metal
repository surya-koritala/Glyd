// The Metal backend's kernels (src/runtime/metal): compiled from this source when the GPU is opened (gpu.rs). Correct first: every kernel is one SIMD
// group of 32 threads a group, activations and sums in f32, weights read as the release stores them (bf16, else f32). Nothing here is tuned.
#include <metal_stdlib>
using namespace metal;

// A bf16 value (its 16 bits) as f32: exact.
inline float bf(ushort h) { return as_type<float>(uint(h) << 16); }

// y[t, n] = sum_k x[t, k] w[n, k]: x [T, K] f32, w [N, K] bf16, y [T, N] f32. Groups (N, T): one SIMD group a value, its lanes over k.
kernel void matmul_bf16(device const float* x [[buffer(0)]], device const ushort* w [[buffer(1)]], device float* y [[buffer(2)]],
                        constant uint& K [[buffer(3)]], constant uint& N [[buffer(4)]],
                        uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const float* xr = x + (ulong)g.y * K;
    device const ushort* wr = w + (ulong)g.x * K;
    float s = 0.0f;
    for (uint k = l; k < K; k += 32) s = fma(xr[k], bf(wr[k]), s);
    s = simd_sum(s);
    if (l == 0) y[(ulong)g.y * N + g.x] = s;
}

// matmul_bf16 of f32 weights.
kernel void matmul_f32(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]],
                       constant uint& K [[buffer(3)]], constant uint& N [[buffer(4)]],
                       uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const float* xr = x + (ulong)g.y * K;
    device const float* wr = w + (ulong)g.x * K;
    float s = 0.0f;
    for (uint k = l; k < K; k += 32) s = fma(xr[k], wr[k], s);
    s = simd_sum(s);
    if (l == 0) y[(ulong)g.y * N + g.x] = s;
}

// The RMS norm of each row of D values of x into y (in place where they are one buffer): x / sqrt(mean(x^2) + eps), times w (mode 0), times 1 + w
// (mode 1), or as it is (mode 2). Groups (rows).
kernel void rms_norm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]],
                     constant uint& D [[buffer(3)]], constant float& eps [[buffer(4)]], constant uint& mode [[buffer(5)]],
                     uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device const float* xr = x + (ulong)g.x * D;
    device float* yr = y + (ulong)g.x * D;
    float s = 0.0f;
    for (uint i = l; i < D; i += 32) s = fma(xr[i], xr[i], s);
    float r = rsqrt(simd_sum(s) / float(D) + eps);
    for (uint i = l; i < D; i += 32) {
        float v = xr[i] * r;
        yr[i] = mode == 0 ? v * w[i] : (mode == 1 ? v * (1.0f + w[i]) : v);
    }
}

// out[i] = silu(g[i]) u[i] for i < n. Groups (ceil(n / 32)).
kernel void silu_mul(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* out [[buffer(2)]],
                     constant uint& n [[buffer(3)]], uint3 grp [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint i = grp.x * 32 + l;
    if (i < n) {
        float a = g[i];
        out[i] = a / (1.0f + exp(-a)) * u[i];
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
// (style 1). Groups (H, T).
kernel void rope(device float* x [[buffer(0)]], device const uint* pos [[buffer(1)]], device const float* inv [[buffer(2)]],
                 constant uint& H [[buffer(3)]], constant uint& hd [[buffer(4)]], constant uint& dim [[buffer(5)]], constant uint& style [[buffer(6)]],
                 constant float& af [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    device float* r = x + ((ulong)g.y * H + g.x) * hd;
    float p = float(pos[g.y]);
    uint half_ = dim / 2;
    for (uint i = l; i < half_; i += 32) {
        float a = p * inv[i];
        float c = precise::cos(a) * af, s = precise::sin(a) * af;
        uint i1 = style == 0 ? i : 2 * i, i2 = style == 0 ? i + half_ : 2 * i + 1;
        float x1 = r[i1], x2 = r[i2];
        r[i1] = x1 * c - x2 * s;
        r[i2] = x2 * c + x1 * s;
    }
}

// Rows of W values of src [T, W] into the cache [ctx, W] at their tokens' positions pos[t]; a position at or past ctx writes nothing (the host
// refuses it first: this holds the cache's bound whatever the buffer holds when the pass runs). Groups (T).
kernel void kv_store(device const float* src [[buffer(0)]], device float* cache [[buffer(1)]], device const uint* pos [[buffer(2)]],
                     constant uint& W [[buffer(3)]], constant uint& ctx [[buffer(4)]],
                     uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    if (pos[g.x] >= ctx) return;
    device const float* s = src + (ulong)g.x * W;
    device float* d = cache + (ulong)pos[g.x] * W;
    for (uint i = l; i < W; i += 32) d[i] = s[i];
}

// Causal attention of each query head of each token over the cache: q [T, H, hd], keys [ctx, KV, hd], values [ctx, KV, vd], out [T, H, vd]; the query
// at position pos[t] reads positions 0 ..= pos[t] of its KV head (h / (H / KV)); scores times `scale`, softmax in f32. Each lane keeps a running
// softmax of the positions it reads (j = lane, lane + 32, ...), and the 32 are joined at the end. Groups (H, T). vd at most 256 (larger reads
// none); a position at or past ctx reads the cache's ctx rows alone (the host refuses it first).
kernel void attention(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]], device const float* vc [[buffer(2)]],
                      device float* out [[buffer(3)]], device const uint* pos [[buffer(4)]], constant uint& H [[buffer(5)]],
                      constant uint& KV [[buffer(6)]], constant uint& hd [[buffer(7)]], constant uint& vd [[buffer(8)]], constant float& scale [[buffer(9)]],
                      constant uint& ctx [[buffer(10)]], uint3 g [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
    uint group = max(H / max(KV, 1u), 1u);
    uint h = g.x, t = g.y, kvh = min(h / group, max(KV, 1u) - 1), p = min(pos[t], max(ctx, 1u) - 1);
    if (vd > 256 || ctx == 0) return;
    device const float* qr = q + ((ulong)t * H + h) * hd;
    float m = -INFINITY, s = 0.0f;
    float acc[256];
    for (uint d = 0; d < vd; d++) acc[d] = 0.0f;
    for (uint j = l; j <= p; j += 32) {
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
    float c = m == -INFINITY ? 0.0f : exp(m - M);
    float S = simd_sum(s * c);
    device float* o = out + ((ulong)t * H + h) * vd;
    for (uint d = 0; d < vd; d++) {
        float v = simd_sum(acc[d] * c);
        if (l == 0) o[d] = v / S;
    }
}
