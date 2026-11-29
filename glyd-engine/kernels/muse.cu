// Muse Spark's own kernels (included by engine.cu after glm.cu and moe.cu; src/dynamic/muse.rs describes the model and src/dynamic/mod.rs and src/moe.rs run them; its attention is the attention
// kind's, kernels/attn.cu; its norms and residual gates residual.cu's, its experts' activation moe.cu's moe_act): the router of fp32 weights, the norm of each expert's output with the weighted sum, the logits'
// soft-cap. bf16 in memory, fp32 inside; the rounding points are transformers' modeling_muse_spark.py's (src/muse_ref.rs: the CPU reference).

// The router's logits [T, E] (fp32) = x [T, H] (bf16) W^T (fp32 [E, H]) times `mult`. A warp an expert of a token: block (token, 8 experts), 256 threads.
extern "C" __global__ void muse_router(const bf16* x, const float* W, float* logits, int E, int H, float mult) {
    const int t = blockIdx.x, e = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (e >= E) return;
    const bf16* xr = x + (size_t)t * H;
    const float* wr = W + (size_t)e * H;
    float s = 0.f;
    for (int i = lane; i < H; i += 32) s = fmaf(b2f(xr[i]), wr[i], s);
    s = warp_sum(s);
    if (lane == 0) logits[(size_t)t * E + e] = s * mult;
}

// Each token's weighted sum of its experts' outputs, as transformers adds them: rows [P, L] (each pair's second product, unweighted, in the plan's order), each normed (input-scaled with w, eps), times
// its weight wts[t k + j] rounded to bf16, added in the order of the experts' ids with each sum rounded, into out [T, L]. Block a token, 256 threads (L up to 256 x 16).
extern "C" __global__ void __launch_bounds__(256) muse_moe_sum(const bf16* rows, const int* inv, const long long* ids, const float* wts, const bf16* w, bf16* out, int k, int L, float eps) {
    const int t = blockIdx.x;
    float acc[16];
#pragma unroll
    for (int j = 0; j < 16; j++) acc[j] = 0.f;
    // (the token's choices by expert id: k is small, a selection pass each)
    long long done = -1;
    for (int c = 0; c < k; c++) {
        long long best = 0x7fffffffffffffffll;
        int bj = -1;
        for (int j = 0; j < k; j++) {
            const long long e = ids[(size_t)t * k + j];
            if (e > done && e < best) {
                best = e;
                bj = j;
            }
        }
        if (bj < 0) break;
        done = best;
        const bf16* xr = rows + (size_t)inv[t * k + bj] * L;
        float v[16], ss = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) {
            const int i = threadIdx.x + j * 256;
            v[j] = i < L ? b2f(f2b(b2f(xr[i]) * b2f(w[i]))) : 0.f;
            ss += v[j] * v[j];
        }
        const float r = rsqrtf(block_sum(ss) / L + eps), wt = wts[(size_t)t * k + bj];
#pragma unroll
        for (int j = 0; j < 16; j++) acc[j] = b2f(f2b(acc[j] + b2f(f2b(b2f(f2b(v[j] * r)) * wt))));
    }
#pragma unroll
    for (int j = 0; j < 16; j++) {
        const int i = threadIdx.x + j * 256;
        if (i < L) out[(size_t)t * L + i] = f2b(acc[j]);
    }
}

// The logits times the output multiplier, then their soft-cap, in place (bf16 [n]): cap tanh(x mult / cap), each step rounded as transformers' bf16 tensors are;
// x mult alone where cap is not above 0 (a head with a multiplier and no soft-cap).
extern "C" __global__ void muse_softcap(bf16* x, int n, float mult, float cap) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float a = b2f(f2b(b2f(x[i]) * mult));
        if (cap <= 0.f) {
            x[i] = f2b(a);
            continue;
        }
        const float b = b2f(f2b(a / cap));
        x[i] = f2b(b2f(f2b(tanhf(b))) * cap);
    }
}

// The logits' four-part correction (`kinds::Head::correction`, ERNIE's multimax), in place after the soft-cap (bf16 [n]): with r the ranges and t the factors
// (rt fp32 [8]: r0 .. r3, then t0 .. t3), x + t0 relu(r0 - x) + t1 relu(x - r1) + t2 relu(r2 - x)^2 + t3 relu(x - r3)^2, the terms added in that order, each
// relu, square, product and sum rounded to bf16 as the head's bf16 tensors are between operations (`runtime::reference::model::correct`). A relu keeps a NaN.
__device__ __forceinline__ float fix_relu(float a) { return (a > 0.f || a != a) ? a : 0.f; }
__device__ __forceinline__ float fix_r(float a) { return b2f(f2b(a)); }
extern "C" __global__ void logit_fix(bf16* x, int n, const float* rt) {
    const float r0 = rt[0], r1 = rt[1], r2 = rt[2], r3 = rt[3], t0 = rt[4], t1 = rt[5], t2 = rt[6], t3 = rt[7];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = b2f(x[i]);
        const float lo = fix_r(fix_relu(r0 - v)), hi = fix_r(fix_relu(v - r1)), lo2 = fix_r(fix_relu(r2 - v)), hi2 = fix_r(fix_relu(v - r3));
        float y = fix_r(v + fix_r(t0 * lo));
        y = fix_r(y + fix_r(t1 * hi));
        y = fix_r(y + fix_r(t2 * fix_r(lo2 * lo2)));
        x[i] = f2b(y + fix_r(t3 * fix_r(hi2 * hi2)));
    }
}
