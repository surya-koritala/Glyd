// A vision tower of described stages (src/runtime/kinds.rs `TowerDesc`, LFM3-VL's the first; src/tower.rs): its kernels beside the engine's dense products and the Qwen-VL
// tower's (vision.cu: the LayerNorm, the bias and the attention over an image's patches, which this tower runs too). The definition is the CPU reference's
// (src/runtime/reference/tower.rs); the rounding where a bf16 reader rounds, the rest in fp32. Included from engine.cu after vision.cu.

// y [n, C] = bf16(w * bf16(x * rsqrt(mean(x^2) + eps))): an RMS norm with a weight, the normed row rounded before the weight's product. Block a row.
extern "C" __global__ void tw_rms(const bf16* x, const bf16* w, bf16* y, int C, float eps) {
    const bf16* r = x + (size_t)blockIdx.x * C;
    float q = 0.f;
    for (int i = threadIdx.x; i < C; i += blockDim.x) {
        const float v = b2f(r[i]);
        q += v * v;
    }
    const float rs = rsqrtf(block_sum(q) / C + eps);
    for (int i = threadIdx.x; i < C; i += blockDim.x) y[(size_t)blockIdx.x * C + i] = f2b(b2f(w[i]) * b2f(f2b(b2f(r[i]) * rs)));
}

// x = bf16(x + y), `total` values: a residual sum.
extern "C" __global__ void tw_add(bf16* x, const bf16* y, long long total) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) x[i] = f2b(b2f(x[i]) + b2f(y[i]));
}

// The gated MLP's middle: gu [rows, 2 I] (a row's gate product in its first I columns, its up product in the last I) to m [rows, I] = bf16(bf16(silu(gate)) * up). total = rows I.
extern "C" __global__ void tw_gate(const bf16* gu, bf16* m, int I, long long total) {
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const long long r = i / I;
        const int c = (int)(i % I);
        const float g = b2f(gu[r * 2 * I + c]);
        m[i] = f2b(b2f(f2b(g / (1.f + expf(-g)))) * b2f(gu[r * 2 * I + I + c]));
    }
}

#define TWD 80  // a head's values padded with zeros to the attention kernel's (vision.cu VHD)

// The heads of a patch's q, k and v products (qkv [n, (H + 2 KV) D]: H query heads, then KV key heads, then KV value heads) into q, k, v [H, n, 80] (zeros past D), a key or
// value head given to each of the H / KV query heads it serves: each query and key head through an RMS norm of its own weight (qn, kn [D]; rounded as tw_rms), then turned by
// the 2D rotary of the patch's (row, column) (pos [n, 2]), the row on the first D / 4 frequencies of each half and the column on the last D / 4 (rot [positions, D / 4, 2]: the
// cos and sin of a position on a frequency, fp32), q cos + rotate_half(q) sin in fp32, rounded once. Block a patch, a thread a head of q, k or v.
extern "C" __global__ void tw_heads(const bf16* qkv, const bf16* qn, const bf16* kn, const int* pos, const float* rot, bf16* q, bf16* k, bf16* v, int n, int H, int KV, int D, float eps) {
    const int t = blockIdx.x, half = D / 2, q4 = D / 4, group = H / KV;
    const bf16* row = qkv + (size_t)t * (H + 2 * KV) * D;
    for (int i = threadIdx.x; i < 3 * H; i += blockDim.x) {
        const int which = i / H, h = i % H;
        const bf16* src = which == 0 ? row + h * D : row + (H + (which - 1) * KV + h / group) * D;
        bf16* out = (which == 0 ? q : which == 1 ? k : v) + ((size_t)h * n + t) * TWD;
        for (int d = D; d < TWD; d++) out[d] = f2b(0.f);
        if (which == 2) {
            for (int d = 0; d < D; d++) out[d] = src[d];
            continue;
        }
        const bf16* w = which == 0 ? qn : kn;
        float y[TWD], ss = 0.f;
        for (int d = 0; d < D; d++) {
            const float x = b2f(src[d]);
            ss += x * x;
        }
        const float rs = rsqrtf(ss / D + eps);
        for (int d = 0; d < D; d++) y[d] = b2f(f2b(b2f(w[d]) * b2f(f2b(b2f(src[d]) * rs))));
        for (int d = 0; d < D; d++) {
            const int j = d % half;
            const float* cs = rot + ((size_t)pos[2 * t + (j < q4 ? 0 : 1)] * q4 + j % q4) * 2;
            const float r = d < half ? -y[d + half] : y[d - half];
            out[d] = f2b(__fadd_rn(__fmul_rn(y[d], cs[0]), __fmul_rn(r, cs[1])));
        }
    }
}

#undef TWD

// The gated depthwise convolution over an image's grid of gh x gw patches, the patches in blocks of m x m (a block after a block in row order, a block's patches in theirs):
// z [n, 3 C] the input product's rows (the input gate at column c, the output gate at C + c, the input at 2 C + c), w [C, K, K] a channel's taps (zeros outside the image);
// y [n, C] = bf16(output gate * bf16(sum of taps * bf16(input gate * input))), the sum in fp32 in the taps' row order. Block a patch, a thread a channel.
extern "C" __global__ void tw_conv(const bf16* z, const bf16* w, bf16* y, int C, int gh, int gw, int m, int K) {
    const int t = blockIdx.x, mm = m * m, bw = gw / m;
    const int row = (t / mm / bw) * m + (t % mm) / m, col = (t / mm % bw) * m + (t % mm) % m, half = K / 2;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float acc = 0.f;
        for (int dy = 0; dy < K; dy++) {
            const int yy = row + dy - half;
            if (yy < 0 || yy >= gh) continue;
            for (int dx = 0; dx < K; dx++) {
                const int xx = col + dx - half;
                if (xx < 0 || xx >= gw) continue;
                const bf16* nb = z + (size_t)(((yy / m) * bw + xx / m) * mm + (yy % m) * m + xx % m) * 3 * C;
                const float g = b2f(f2b(b2f(nb[c]) * b2f(nb[2 * C + c])));
                acc = __fadd_rn(acc, __fmul_rn(b2f(w[((size_t)c * K + dy) * K + dx]), g));
            }
        }
        y[(size_t)t * C + c] = f2b(b2f(z[(size_t)t * 3 * C + C + c]) * b2f(f2b(acc)));
    }
}
