// The gated short convolution's kernels (src/runtime/kinds.rs `ShortConv`, LFM's conv layers; included by engine.cu after nemotron.cu; src/kern/short_conv.rs's table runs them
// for the executor's `Op::ShortConv`). The definition is the CPU reference's (src/runtime/reference/short_conv.rs): the input product's rows are B, C and x, the hidden
// width each; u = B x; each channel of u through its own causal convolution of K taps (the oldest first, the last the token's own u; no bias, no activation); y = C conv(u).
// bf16 in memory, fp32 inside: u is the fp32 product of two bf16 values (exact), the state holds it as it is, the sum is fp32, and y is rounded once.

#define SC_TAPS 16  // the most taps a channel (the lowering refuses more)

// n rows of one sequence, one after another: x [n, xs] the input product's rows (B at column c, C at ch + c, x at 2 ch + c), w [ch, K] bf16 (a channel's taps, the oldest
// first), st fp32 [ch, K - 1] the channel's last K - 1 values of u (the oldest first), read and left holding the last K - 1 of these rows; y [n, ch]. A thread a channel and a run of `cut`
// rows (causal_conv.h).
template <typename Keep>
__device__ __forceinline__ void sc_conv_of(const bf16* x, int xs, const bf16* w, const float* st, const Keep& to, bf16* y, int run, int cut, int n, int ch, int K) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch || K < 1 || K > SC_TAPS) return;
    const int H = K - 1;
    float wk[SC_TAPS];
    for (int j = 0; j < K; j++) wk[j] = b2f(w[(size_t)c * K + j]);
    const size_t kept = (size_t)c * H;
    auto in = [&](int t) {
        const bf16* row = x + (size_t)t * xs;
        return b2f(row[c]) * b2f(row[2 * ch + c]);
    };
    causal_walk<SC_TAPS, Keep::each>(run, cut, n, H, in, [&](int j) { return st[kept + j]; }, [&](int t, int j, float v) { to.at(t)[kept + j] = v; }, [&](int t, const float* s, float u) {
        float acc = 0.f;
        for (int j = 0; j < H; j++) acc = fmaf(wk[j], s[j], acc);
        acc = fmaf(wk[H], u, acc);
        y[(size_t)t * ch + c] = f2b(b2f(x[(size_t)t * xs + ch + c]) * acc);
    });
}

// (blocks of 256 threads, which the bound says: a thread's taps and history may be held in registers; grid ch / 256 by the pass's runs)
extern "C" __global__ void __launch_bounds__(256) sc_conv(const bf16* x, int xs, const bf16* w, float* st, bf16* y, int n, int ch, int K, int cut) {
    waits_first();
    sc_conv_of(x, xs, w, st, KeepLast<float>{st}, y, blockIdx.y, cut, n, ch, K);
}

// The short convolution with its residual and no gate (src/runtime/kinds.rs `ConvRes`, Inkling's on an attention's keys, values and output and on a feed-forward's
// output; src/runtime/reference/short_conv.rs `residual_step`): x [n, xs] in place, its first ch columns (the caller offsets x to the columns convolved), each channel's
// u through its K taps (w bf16 [ch, K], the oldest first) over the state st fp32 [ch, K - 1] (the channel's last K - 1 inputs, the oldest first, read and left holding
// the last K - 1 of these rows), plus u: y = conv(u) + u, fp32, rounded once; with div > 0 (Inkling 2's, `ConvRes::scaled`) y = (conv(u) + u) / div, the division fp32
// (div 0: none, Inkling's). A thread a channel, its rows one after another: each row's value read before it is written.
template <typename Keep>
__device__ __forceinline__ void sc_res_of(bf16* x, int xs, const bf16* w, const float* st, const Keep& to, int n, int ch, int K, float div) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch || K < 1 || K > SC_TAPS) return;
    const int H = K - 1;
    float wk[SC_TAPS], s[SC_TAPS];
    for (int j = 0; j < K; j++) wk[j] = b2f(w[(size_t)c * K + j]);
    for (int j = 0; j < H; j++) s[j] = st[(size_t)c * H + j];
    for (int t = 0; t < n; t++) {
        bf16* at = x + (size_t)t * xs + c;
        const float u = b2f(*at);
        float acc = 0.f;
        for (int j = 0; j < H; j++) acc = fmaf(wk[j], s[j], acc);
        acc = fmaf(wk[H], u, acc);
        *at = f2b(div > 0.f ? (acc + u) / div : acc + u);
        for (int j = 0; j + 1 < H; j++) s[j] = s[j + 1];
        if (H > 0) s[H - 1] = u;
        if (Keep::each || t + 1 == n)
            for (int j = 0; j < H; j++) to.at(t)[(size_t)c * H + j] = s[j];
    }
}

// (blocks of 256 threads, as sc_conv's)
extern "C" __global__ void __launch_bounds__(256) sc_res(bf16* x, int xs, const bf16* w, float* st, int n, int ch, int K, float div) {
    waits_first();
    sc_res_of(x, xs, w, st, KeepLast<float>{st}, n, ch, K, div);
}

// sc_res of a step's rows that decode, a sequence's token and the tokens guessed to follow it (grid ch / 256 by rows): the rows' states by the table sts (`RowStates`; a
// padding row is left as it is), row r of x in place. A sequence's rows run in its first one's blocks, as sc_res runs them.
extern "C" __global__ void __launch_bounds__(256) sc_res_rows(bf16* x, int xs, const bf16* w, const unsigned long long* sts, int ss, int ch, int K, float div) {
    waits_first();
    const int r = blockIdx.y;
    const RowStates s{sts, ss};
    if (!s.from(r) || s.follows(r)) return;
    sc_res_of(x + (size_t)r * xs, xs, w, reinterpret_cast<const float*>(s.from(r)), KeepEach<float>{s, r}, s.run(r, gridDim.y), ch, K, div);
}

// Inkling 2's dynamic convolution with its residual (src/runtime/kinds.rs `Attn::kv_dyn`, its full layers' keys and values; src/runtime/reference/short_conv.rs
// `dynamic_step`): x [n, xs] in place, its first ch columns (channels of `heads` heads, ch / heads a head), each channel's u through its K taps, tap j (the token j back,
// the token's own at 0) w[j][c] + p[h][j]: w bf16 [K, ch] the static taps (the token's own first), p the row's own taps, bf16 at dyn + t ds + h K + j (head h's K
// together); over the state st fp32 [ch, K - 1] (the channel's last K - 1 inputs, the oldest first, read and left holding the last K - 1 of these rows); y = (sum over
// j of tap_j u_(t - j), from j = 0, + u) / div, fp32, rounded once. A thread a channel, its rows one after another.
template <typename Keep>
__device__ __forceinline__ void sc_dyn_of(bf16* x, int xs, const bf16* w, const bf16* dyn, int ds, const float* st, const Keep& to, int n, int ch, int heads, int K, float div) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ch || K < 1 || K > SC_TAPS || heads < 1 || ch % heads != 0 || !(div > 0.f)) return;
    const int H = K - 1, hd = c / (ch / heads);
    float wk[SC_TAPS], s[SC_TAPS];
    for (int j = 0; j < K; j++) wk[j] = b2f(w[(size_t)j * ch + c]);
    for (int j = 0; j < H; j++) s[j] = st[(size_t)c * H + j];
    for (int t = 0; t < n; t++) {
        bf16* at = x + (size_t)t * xs + c;
        const bf16* own = dyn + (size_t)t * ds + (size_t)hd * K;
        const float u = b2f(*at);
        float acc = 0.f;
        acc = fmaf(wk[0] + b2f(own[0]), u, acc);
        for (int j = 1; j < K; j++) acc = fmaf(wk[j] + b2f(own[j]), s[H - j], acc);
        *at = f2b((acc + u) / div);
        for (int j = 0; j + 1 < H; j++) s[j] = s[j + 1];
        if (H > 0) s[H - 1] = u;
        if (Keep::each || t + 1 == n)
            for (int j = 0; j < H; j++) to.at(t)[(size_t)c * H + j] = s[j];
    }
}

// (blocks of 256 threads, as sc_res's)
extern "C" __global__ void __launch_bounds__(256) sc_dyn(bf16* x, int xs, const bf16* w, const bf16* dyn, int ds, float* st, int n, int ch, int heads, int K, float div) {
    waits_first();
    sc_dyn_of(x, xs, w, dyn, ds, st, KeepLast<float>{st}, n, ch, heads, K, div);
}

// sc_dyn of a step's rows that decode, a sequence's token and the tokens guessed to follow it (grid ch / 256 by rows): the rows' states by the table sts (`RowStates`; a padding
// row is left as it is), row r of x in place and of the taps' product at dyn + r ds. A sequence's rows run in its first one's blocks, as sc_dyn runs them.
extern "C" __global__ void __launch_bounds__(256) sc_dyn_rows(bf16* x, int xs, const bf16* w, const bf16* dyn, int ds, const unsigned long long* sts, int ss, int ch,
                                                               int heads, int K, float div) {
    waits_first();
    const int r = blockIdx.y;
    const RowStates s{sts, ss};
    if (!s.from(r) || s.follows(r)) return;
    sc_dyn_of(x + (size_t)r * xs, xs, w, dyn + (size_t)r * ds, ds, reinterpret_cast<const float*>(s.from(r)), KeepEach<float>{s, r}, s.run(r, gridDim.y), ch, heads, K, div);
}

// Inkling 2's L2 clips (src/runtime/kinds.rs `L2Clip`; the reference's `L2Clip::clip`): x [n, xs] in place, `heads` heads of `dim` values from column 0 (the caller offsets
// x), each head's values times its learned scale (w bf16 [heads, dim]; null: none), then times min(1, t / (|v| + 1e-6)), |v| the scaled head's L2 length, fp32, rounded
// once. A block a (row, head), a thread a value (dim up to 512, in blocks of a warp's multiple: the threads past dim hold zeros).
extern "C" __global__ void __launch_bounds__(512) head_clip(bf16* x, int xs, const bf16* w, int heads, int dim, float t) {
    waits_first();
    const int r = blockIdx.x, h = blockIdx.y, c = threadIdx.x;
    __shared__ float part[16];
    bf16* at = x + (size_t)r * xs + (size_t)h * dim;
    float v = 0.f;
    if (c < dim) v = b2f(at[c]) * (w ? b2f(w[(size_t)h * dim + c]) : 1.f);
    float ss = v * v;
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((c & 31) == 0) part[c >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++) tot += part[i];
    const float f = fminf(1.f, t / (sqrtf(tot) + 1e-6f));
    if (c < dim) at[c] = f2b(v * f);
}

// sc_conv of a step's rows that decode, a sequence's token and the tokens guessed to follow it (grid ch / 256 by rows): the rows' states by the table sts (causal_conv.h
// `RowStates`; a padding row's output is zeroed), row r's input row r of x, its output row r of y. A sequence's rows run in its first one's blocks, as sc_conv runs them.
extern "C" __global__ void __launch_bounds__(256) sc_conv_rows(const bf16* x, int xs, const bf16* w, const unsigned long long* sts, int ss, bf16* y, int ch, int K) {
    waits_first();
    const int r = blockIdx.y;
    const RowStates s{sts, ss};
    if (!s.from(r)) {
        const int c = blockIdx.x * blockDim.x + threadIdx.x;
        if (c < ch) y[(size_t)r * ch + c] = f2b(0.f);
        return;
    }
    if (s.follows(r)) return;
    const int n = s.run(r, gridDim.y);
    sc_conv_of(x + (size_t)r * xs, xs, w, reinterpret_cast<const float*>(s.from(r)), KeepEach<float>{s, r}, y + (size_t)r * ch, 0, n, n, ch, K);
}
