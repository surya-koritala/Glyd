// The decode kernels of recurrent states that are written now and then (src/dynamic/held_rows.rs), a kind of layer after another, for every family with the kind: a step's rows leave their notes in
// their sequence's ring instead of moving its state, and the rows held there since the state was written are run again in registers before them (causal_conv.h: the rows' table, the word that
// says which). Each kind has the step's kernel and one that writes the state after some of the held rows elsewhere or home, which the states of past inputs share. After qwen35.cu, qwen4x.cu and
// nemotron.cu, whose arithmetic of a row they have.

// conv_silu_rows of sequences whose states are written now and then (causal_conv.h `HeldStates`): a row's note is its input, so the inputs before a step's rows are the last three of the
// state's and the held rows'.
extern "C" __global__ void conv_silu_held(const bf16* x, int xs, const bf16* w, const unsigned long long* tab, int i, int nst, bf16* y, int C) {
    waits_first();
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x, H = 3;
    if (c >= C) return;
    const HeldStates<bf16> s{tab, i, nst};
    bf16 *st = s.state(r), *notes = s.notes(r);
    if (!st) {
        y[(size_t)r * C + c] = f2b(0.f);
        return;
    }
    const HeldWord h = s.word(r);
    if (!h.rows) return;
    x += (size_t)r * xs;
    auto in = [&](int k) { return k < h.held ? held_input(st, notes, h, H, C, c, k) : x[(size_t)(k - h.held) * xs + c]; };
    const float w0 = wval(w[c * 4]), w1 = wval(w[c * 4 + 1]), w2 = wval(w[c * 4 + 2]), w3 = wval(w[c * 4 + 3]);
    causal_walk<H, false>(
        0, h.rows, h.rows, H, [&](int t) { return b2f(x[(size_t)t * xs + c]); }, [&](int j) { return b2f(in(h.held - H + j)); }, [](int, int, float) {},
        [&](int t, const float* v, float xv) { y[(size_t)(r + t) * C + c] = silu_taps(w0, w1, w2, w3, v, xv); });
    keep_inputs<H>(st, notes, h, H, C, c, in);
}

// The dilated causal convolution of an n-gram embedding and its sum into the streams (qx_ple_conv_rows, whose arithmetic a row's is) of sequences whose states are written now and then: a row's
// note is its input, and a tap reads the input its `dil` rows back wherever that is. Grid ceil(C / 256) by rows.
extern "C" __global__ void ngram_conv_held(const bf16* gvn, const bf16* gv, const bf16* w, const unsigned long long* tab, int i, int nst, bf16* x, int C, int K, int dil) {
    waits_first();
    const int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y, H = (K - 1) * dil;
    const HeldStates<bf16> s{tab, i, nst};
    bf16 *st = s.state(r), *notes = s.notes(r);
    if (c >= C || !st) return;
    const HeldWord h = s.word(r);
    if (!h.rows) return;
    auto in = [&](int k) { return k < h.held ? held_input(st, notes, h, H, C, c, k) : gvn[(size_t)(r + k - h.held) * C + c]; };
    for (int t = 0; t < h.rows; t++) {
        // (taps oldest first: tap k reads the input dil (K - 1 - k) rows back, the last this row's)
        float acc = __fmul_rn(b2f(w[(size_t)c * K]), b2f(in(h.held + t - H)));
        for (int k = 1; k < K; k++) acc = __fadd_rn(acc, __fmul_rn(b2f(w[(size_t)c * K + k]), b2f(in(h.held + t - dil * (K - 1 - k)))));
        const float a = qx_r(acc);
        const float y = qx_r(a * qx_sig(a));
        const size_t at = (size_t)(r + t) * C + c;
        x[at] = f2b(b2f(x[at]) + qx_r(b2f(gv[at]) + y));
    }
    keep_inputs<HELD_INPUTS>(st, notes, h, H, C, c, in);
}

// The n-gram embedding's rows (qx_ngram_rows_lead) of sequences whose states are written now and then: a row's note is its token's id as the state holds it. Block r a row of the step; a
// sequence's rows, of which each reads the ones before it, in its first one's.
extern "C" __global__ void ngram_rows_held(const int* tok, const unsigned long long* tab, int i, int nst, const unsigned long long* mult, const unsigned long long* sizes,
                                           const unsigned long long* offsets, const bf16* table, bf16* e, int H, int per, int row, int eos, int order, const int* map, int segments) {
    waits_first();
    const int r = blockIdx.x, back = order - 1;
    const HeldStates<int> s{tab, i, nst};
    int *st = s.state(r), *notes = s.notes(r);
    e += (size_t)r * H * row;
    if (!st) {
        for (int j = threadIdx.x; j < H * row; j += blockDim.x) e[j] = f2b(0.f);
        return;
    }
    const HeldWord h = s.word(r);
    if (!h.rows) return;
    tok += r;
    // (as the state holds them: + 1, and 0 before the sequence)
    auto in = [&](int k) { return k < h.held ? held_input(st, notes, h, back, 1, 0, k) : (map ? map[tok[k - h.held]] : tok[k - h.held]) + 1; };
    const int pad = map ? map[eos] : eos;
    for (int t = 0; table && t < h.rows; t++) {
        unsigned long long mixed[4];
        qx_ngram_hash(mixed, mult, eos, order, segments, [&](int p) {
            const int v = in(h.held + t - p);
            return v > 0 ? v - 1 : pad;
        });
        qx_ngram_row(e + (size_t)t * H * row, table, mixed, sizes, offsets, H, per, row);
    }
    __syncthreads();
    if (threadIdx.x == 0) keep_inputs<QX_HIST>(st, notes, h, back, 1, 0, in);
}

// A state of the last H inputs of C values after the word's `keep` rows, all of them held, written to `to` (grid C / 256): `st` and the ring are left as they are, where `to` is not `st`.
extern "C" __global__ void inputs_held_state(const bf16* st, const bf16* notes, unsigned long long word, bf16* to, int C, int H) {
    waits_first();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const HeldWord h(word);
    bf16 last[HELD_INPUTS];
    for (int j = 0; j < H; j++) last[j] = held_input(st, notes, h, H, C, c, h.keep - H + j);
    for (int j = 0; j < H; j++) to[(size_t)j * C + c] = last[j];
}

// The rows a sequence holds beside its state (causal_conv.h `HeldStates`), run again in registers. A row's notes are fp32, what it adds to the state: its normed keys [nk, 128], the change of each
// value column d = beta (v - S^T k) [nv, 128], the decays exp(g) [nv]. Run again, S = exp(g) S, then S += k d: the values and the order of the row's own step, so the state is the same bits. A
// thread has the element j of head h's key and of its value column; `ask` reads the notes of the rows to run, all of them before anything waits for one, and `run` takes S, the thread's column of
// the state, through them, leaving it at `to` (its elements 128 apart) after `keep` rows.
struct GdnHeld {
    float key[HELD], change[HELD], decay;
    __device__ __forceinline__ void ask(const float* notes, const HeldWord& w, int h, int j, int nk, int nv) {
        const int kh = h / (nv / nk), kd = nk * 128, row = kd + nv * 129;
        decay = 0.f;
#pragma unroll
        for (int t = 0; t < HELD; t++) {
            const float* x = notes + (size_t)w.at(t < w.held ? t : 0) * row;
            key[t] = w.held ? x[kh * 128 + j] : 0.f;
            change[t] = w.held ? x[kd + h * 128 + j] : 0.f;
        }
        if (j < w.held) decay = notes[(size_t)w.at(j) * row + kd + nv * 128 + h];
    }
    // ks, ds: the block's shared memory, a row's keys, and its changes and then its decay
    __device__ __forceinline__ void run(float* S, float (*ks)[128], float (*ds)[129], int held, int keep, int j, float* to) const {
        if (!held) return;
#pragma unroll
        for (int t = 0; t < HELD; t++) {
            ks[t][j] = key[t];
            ds[t][j] = change[t];
        }
        if (j < HELD) ds[j][128] = decay;
        __syncthreads();
        for (int t = 0; t < held; t++) {
            const float d = ds[t][j], g = ds[t][128];
            const float4* k4 = reinterpret_cast<const float4*>(ks[t]);
#pragma unroll
            for (int i = 0; i < 32; i++) {
                const float4 k = k4[i];
                S[4 * i] = fmaf(k.x, d, S[4 * i] * g);
                S[4 * i + 1] = fmaf(k.y, d, S[4 * i + 1] * g);
                S[4 * i + 2] = fmaf(k.z, d, S[4 * i + 2] * g);
                S[4 * i + 3] = fmaf(k.w, d, S[4 * i + 3] * g);
            }
            if (t + 1 == keep) {
#pragma unroll
                for (int i = 0; i < 128; i++) to[i * 128] = S[i];
            }
        }
    }
};

// gdn_recurrent_rows of sequences whose states are written now and then (grid nv by rows): their states, their rings and what the step does with them by the table `tab` (causal_conv.h `HeldStates`).
// A sequence's rows run in its first one's blocks: the held ones again, then the step's own, whose arithmetic is gdn_recurrent's; each of these leaves its notes. Each row's inputs are read while
// the row before it is computed.
extern "C" __global__ void __launch_bounds__(128, 1) gdn_held_rows(const bf16* xc, int C, const bf16* ba, int sba, const float* A_log, const bf16* dt_bias, const unsigned long long* tab, int i,
                                                                   int nst, bf16* core, int nk, int nv) {
    waits_first();
    const int h = blockIdx.x, r = blockIdx.y, j = threadIdx.x, lane = j & 31, wp = j >> 5;
    const HeldStates<float> s{tab, i, nst};
    float *st = s.state(r), *notes = s.notes(r);
    bf16* out = core + ((size_t)r * nv + h) * 128 + j;
    if (!st) {
        *out = f2b(0.f);
        return;
    }
    const HeldWord w = s.word(r);
    if (!w.rows) return;
    st += (size_t)h * 128 * 128 + j;
    const int kh = h / (nv / nk), kd = nk * 128, row = kd + nv * 129;
    __shared__ __align__(16) float ks[HELD][128];
    __shared__ __align__(16) float qk[2][128];
    __shared__ float ds[HELD][129];
    __shared__ float red[2][4];
    float S[128];
    GdnHeld again;
    again.ask(notes, w, h, j, nk, nv);
#pragma unroll
    for (int e = 0; e < 128; e++) S[e] = st[e * 128];
    const float Ah = -expf(A_log[h]), dtb = b2f(dt_bias[h]), scale = rsqrtf(128.f);
    xc += (size_t)r * C;
    ba += (size_t)r * sba;
    float qv = b2f(xc[kh * 128 + j]), kv = b2f(xc[kd + kh * 128 + j]), vv = b2f(xc[2 * kd + h * 128 + j]), bb = b2f(ba[h]), aa = b2f(ba[nv + h]);
    again.run(S, ks, ds, w.held, w.keep, j, st);
    for (int t = 0; t < w.rows; t++) {
        const float q = qv, k = kv, v = vv, b = bb, a = aa;
        {
            const int next = t + 1 < w.rows ? t + 1 : t;
            const bf16 *x = xc + (size_t)next * C, *y = ba + (size_t)next * sba;
            qv = b2f(x[kh * 128 + j]), kv = b2f(x[kd + kh * 128 + j]), vv = b2f(x[2 * kd + h * 128 + j]), bb = b2f(y[h]), aa = b2f(y[nv + h]);
        }
        float sq = warp_sum(q * q), sk = warp_sum(k * k);
        if (lane == 0) {
            red[0][wp] = sq;
            red[1][wp] = sk;
        }
        __syncthreads();
        sq = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
        sk = (red[1][0] + red[1][1]) + (red[1][2] + red[1][3]);
        const float kn = k * rsqrtf(sk + 1e-6f);
        qk[0][j] = q * rsqrtf(sq + 1e-6f) * scale;
        qk[1][j] = kn;
        const float beta = 1.f / (1.f + expf(-b)), decay = expf(Ah * softplus_f(a + dtb));
        __syncthreads();
        const float4 *q4 = reinterpret_cast<const float4*>(qk[0]), *k4 = reinterpret_cast<const float4*>(qk[1]);
        float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
#pragma unroll
        for (int e = 0; e < 32; e++) {
            const float4 kk = k4[e];
            S[4 * e] *= decay;
            S[4 * e + 1] *= decay;
            S[4 * e + 2] *= decay;
            S[4 * e + 3] *= decay;
            m0 = fmaf(S[4 * e], kk.x, m0);
            m1 = fmaf(S[4 * e + 1], kk.y, m1);
            m2 = fmaf(S[4 * e + 2], kk.z, m2);
            m3 = fmaf(S[4 * e + 3], kk.w, m3);
        }
        const float d = (v - ((m0 + m1) + (m2 + m3))) * beta;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
        for (int e = 0; e < 32; e++) {
            const float4 kk = k4[e], qq = q4[e];
            S[4 * e] = fmaf(kk.x, d, S[4 * e]);
            S[4 * e + 1] = fmaf(kk.y, d, S[4 * e + 1]);
            S[4 * e + 2] = fmaf(kk.z, d, S[4 * e + 2]);
            S[4 * e + 3] = fmaf(kk.w, d, S[4 * e + 3]);
            o0 = fmaf(S[4 * e], qq.x, o0);
            o1 = fmaf(S[4 * e + 1], qq.y, o1);
            o2 = fmaf(S[4 * e + 2], qq.z, o2);
            o3 = fmaf(S[4 * e + 3], qq.w, o3);
        }
        out[(size_t)t * nv * 128] = f2b((o0 + o1) + (o2 + o3));
        float* y = notes + (size_t)w.at(w.held + t) * row;
        if (h == kh * (nv / nk)) y[kh * 128 + j] = kn;
        y[kd + h * 128 + j] = d;
        if (j == 0) y[kd + nv * 128 + h] = decay;
        if (w.held + t + 1 == w.keep) {
#pragma unroll
            for (int e = 0; e < 128; e++) st[e * 128] = S[e];
        }
        __syncthreads();
    }
}

// The state gdn_held_rows would write after the word's `keep` rows, all of them held, written to `to` (grid nv): `st` and the ring are left as they are, where `to` is not `st`.
extern "C" __global__ void __launch_bounds__(128, 1) gdn_held_state(const float* st, const float* notes, unsigned long long word, float* to, int nk, int nv) {
    waits_first();
    const int h = blockIdx.x, j = threadIdx.x;
    const HeldWord w(word);
    __shared__ __align__(16) float ks[HELD][128];
    __shared__ float ds[HELD][129];
    float S[128];
    GdnHeld again;
    again.ask(notes, w, h, j, nk, nv);
    const size_t at = (size_t)h * 128 * 128 + j;
#pragma unroll
    for (int e = 0; e < 128; e++) S[e] = st[at + e * 128];
    again.run(S, ks, ds, w.held, w.keep, j, to + at);
}

// nh_conv_rows of sequences whose states are written now and then, as conv_silu_held of conv_silu_rows.
extern "C" __global__ void nh_conv_held(const bf16* x, int xs, const bf16* w, const bf16* bias, const unsigned long long* tab, int i, int nst, bf16* y, int C) {
    waits_first();
    const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x, H = 3;
    if (c >= C) return;
    const HeldStates<bf16> s{tab, i, nst};
    bf16 *st = s.state(r), *notes = s.notes(r);
    if (!st) {
        y[(size_t)r * C + c] = f2b(0.f);
        return;
    }
    const HeldWord h = s.word(r);
    if (!h.rows) return;
    x += (size_t)r * xs;
    auto in = [&](int k) { return k < h.held ? held_input(st, notes, h, H, C, c, k) : x[(size_t)(k - h.held) * xs + c]; };
    const float w0 = b2f(w[c * 4]), w1 = b2f(w[c * 4 + 1]), w2 = b2f(w[c * 4 + 2]), w3 = b2f(w[c * 4 + 3]), bb = b2f(bias[c]);
    causal_walk<H, false>(
        0, h.rows, h.rows, H, [&](int t) { return b2f(x[(size_t)t * xs + c]); }, [&](int j) { return b2f(in(h.held - H + j)); }, [](int, int, float) {},
        [&](int t, const float* v, float xv) { y[(size_t)(r + t) * C + c] = nh_taps(w0, w1, w2, w3, bb, v, xv); });
    keep_inputs<H>(st, notes, h, H, C, c, in);
}

// The rows a sequence of the selective scan holds beside its state (causal_conv.h `HeldStates`), run again in registers. A row's note is what it adds to the state S [nh, 64, 128]: dt x of every
// channel [nh, 64] and the decay exp(A dt) of every head [nh], fp32, filled up to four values, and B [ng, 128] as the row has it (bf16). Run again, S = decay S + dt x B^T: the values and the order
// of the row's own step, so the state is the same bits. A warp has NH_W channels of a head, a lane four of the state's 128 of each: the rows' B is read once for them. `ask` reads the notes of the
// rows to run, all of them before anything waits for one; `run` takes the thread's part of the state through them, leaving it at `to` after `keep` rows.
#define NH_W 4
struct ScanHeld {
    float4 dx[HELD];
    float decay[HELD];
    uint2 b[HELD];
    // where a row's note has its B, and its size, in floats
    __device__ __forceinline__ static int in_at(int nh) { return (nh * (NH_P + 1) + 3) & ~3; }
    __device__ __forceinline__ static int size(int nh, int ng) { return in_at(nh) + ng * (NH_N / 2); }
    __device__ __forceinline__ void ask(const float* notes, const HeldWord& w, int h, int p, int lane, int nh, int ng) {
        const int row = size(nh, ng), g = h / (nh / ng);
#pragma unroll
        for (int t = 0; t < HELD; t++) {
            dx[t] = make_float4(0.f, 0.f, 0.f, 0.f);
            decay[t] = 0.f;
            b[t] = make_uint2(0u, 0u);
            if (t < w.held) {
                const float* x = notes + (size_t)w.at(t) * row;
                dx[t] = *reinterpret_cast<const float4*>(x + h * NH_P + p);
                decay[t] = x[nh * NH_P + h];
                b[t] = *reinterpret_cast<const uint2*>(x + in_at(nh) + g * (NH_N / 2) + lane * 2);
            }
        }
    }
    // a row on the thread's part of the state
    __device__ __forceinline__ static void step(float4* S, float4 dx, float decay, uint2 b) {
        const float2 lo = bf2(b.x), hi = bf2(b.y);
        const float d[NH_W] = {dx.x, dx.y, dx.z, dx.w};
#pragma unroll
        for (int c = 0; c < NH_W; c++) {
            S[c].x = fmaf(d[c], lo.x, S[c].x * decay);
            S[c].y = fmaf(d[c], lo.y, S[c].y * decay);
            S[c].z = fmaf(d[c], hi.x, S[c].z * decay);
            S[c].w = fmaf(d[c], hi.y, S[c].w * decay);
        }
    }
    __device__ __forceinline__ void run(float4* S, int held, int keep, float4* to) const {
#pragma unroll
        for (int t = 0; t < HELD; t++) {
            if (t >= held) break;
            step(S, dx[t], decay[t], b[t]);
            if (t + 1 == keep) scan_state(S, to);
        }
    }
    // the thread's part of the state, written: its channels are 32 float4 apart
    __device__ __forceinline__ static void scan_state(const float4* S, float4* to) {
#pragma unroll
        for (int c = 0; c < NH_W; c++) to[c * (NH_N / 4)] = S[c];
    }
};

// warp_sum of NH_W values of every lane, in the order warp_sum adds each of them, in 6 exchanges for its 5 each: after a step a value needs half the lanes, so the upper and the lower half go on with
// two values each, and then with one. A lane is left with the sum of value lane / 8.
__device__ __forceinline__ float warp_sum4(const float* v, int lane) {
    const bool hi = lane & 16, second = lane & 8;
    float a = hi ? v[2] : v[0], b = hi ? v[3] : v[1];
    a += __shfl_xor_sync(0xffffffffu, hi ? v[0] : v[2], 16);
    b += __shfl_xor_sync(0xffffffffu, hi ? v[1] : v[3], 16);
    float s = second ? b : a;
    s += __shfl_xor_sync(0xffffffffu, second ? a : b, 8);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// nh_ssm_rows of sequences whose states are written now and then (grid nh by 64 / (warps NH_W) by rows): their states, their rings and what the step does with them by the table `tab` (causal_conv.h
// `HeldStates`). A sequence's rows run in its first one's blocks: the held ones again, then the step's own, whose arithmetic is nh_ssm's; each of these leaves its notes. Each row's inputs are read
// while the row before it is computed.
extern "C" __global__ void __launch_bounds__(256) nh_ssm_held(const bf16* xc, int cs, const bf16* dtr, int dts, const bf16* dt_bias, const bf16* A_log, const bf16* Dp, const unsigned long long* tab,
                                                              int i, int nst, bf16* y, int nh, int ng, float dt_min) {
    waits_first();
    const int h = blockIdx.x, r = blockIdx.z, lane = threadIdx.x & 31, wp = blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5), p = wp * NH_W;
    const HeldStates<float> s{tab, i, nst};
    float *st = s.state(r), *notes = s.notes(r);
    bf16* out = y + ((size_t)r * nh + h) * NH_P + p;
    if (!st) {
        if (lane < NH_W) out[lane] = f2b(0.f);
        return;
    }
    const HeldWord w = s.word(r);
    if (!w.rows) return;
    const int di = nh * NH_P, g = h / (nh / ng), row = ScanHeld::size(nh, ng);
    float4* at = reinterpret_cast<float4*>(st + ((size_t)h * NH_P + p) * NH_N + lane * 4);
    ScanHeld again;
    again.ask(notes, w, h, p, lane, nh, ng);
    float4 S[NH_W];
#pragma unroll
    for (int c = 0; c < NH_W; c++) S[c] = at[c * (NH_N / 4)];
    const float Ah = -expf(b2f(A_log[h])), dtb = b2f(dt_bias[h]), Dh = b2f(Dp[h]);
    xc += (size_t)r * cs;
    dtr += (size_t)r * dts;
    // a row's own: x of the warp's channels, B and C of the thread's four of the state, dt
    struct In {
        uint2 x, b, c;
        float dt;
    };
    auto read = [&](int t) {
        const bf16* q = xc + (size_t)t * cs;
        const bf16* bc = q + di + g * NH_N + lane * 4;
        return In{*reinterpret_cast<const uint2*>(q + h * NH_P + p), *reinterpret_cast<const uint2*>(bc), *reinterpret_cast<const uint2*>(bc + ng * NH_N), b2f(dtr[(size_t)t * dts + h])};
    };
    In next = read(0);
    again.run(S, w.held, w.keep, at);
    for (int t = 0; t < w.rows; t++) {
        const In v = next;
        if (t + 1 < w.rows) next = read(t + 1);
        const float dt = fmaxf(softplus_f(v.dt + dtb), dt_min), decay = expf(Ah * dt);
        const float2 x01 = bf2(v.x.x), x23 = bf2(v.x.y), c01 = bf2(v.c.x), c23 = bf2(v.c.y);
        const float x[NH_W] = {x01.x, x01.y, x23.x, x23.y};
        const float4 dx = make_float4(dt * x[0], dt * x[1], dt * x[2], dt * x[3]);
        ScanHeld::step(S, dx, decay, v.b);
        float acc[NH_W];
#pragma unroll
        for (int c = 0; c < NH_W; c++) {
            acc[c] = fmaf(S[c].x, c01.x, 0.f);
            acc[c] = fmaf(S[c].y, c01.y, acc[c]);
            acc[c] = fmaf(S[c].z, c23.x, acc[c]);
            acc[c] = fmaf(S[c].w, c23.y, acc[c]);
        }
        const float sum = warp_sum4(acc, lane), mine = lane & 16 ? (lane & 8 ? x[3] : x[2]) : (lane & 8 ? x[1] : x[0]);
        if ((lane & 7) == 0) out[(size_t)t * di + (lane >> 3)] = f2b(fmaf(Dh, mine, sum));
        float* note = notes + (size_t)w.at(w.held + t) * row;
        if (lane == 0) *reinterpret_cast<float4*>(note + h * NH_P + p) = dx;
        if (lane == 0 && wp == 0) note[nh * NH_P + h] = decay;
        if (wp == 0 && h == g * (nh / ng)) *reinterpret_cast<uint2*>(note + ScanHeld::in_at(nh) + g * (NH_N / 2) + lane * 2) = v.b;
        if (w.held + t + 1 == w.keep) ScanHeld::scan_state(S, at);
    }
}

// The state nh_ssm_held would write after the word's `keep` rows, all of them held, written to `to` (grid nh by 64 / (warps NH_W)): `st` and the ring are left as they are, where `to` is not `st`.
extern "C" __global__ void __launch_bounds__(256) nh_held_state(const float* st, const float* notes, unsigned long long word, float* to, int nh, int ng) {
    waits_first();
    const int h = blockIdx.x, lane = threadIdx.x & 31, p = (blockIdx.y * (blockDim.x >> 5) + (threadIdx.x >> 5)) * NH_W;
    const HeldWord w(word);
    const size_t at = ((size_t)h * NH_P + p) * NH_N + lane * 4;
    const float4* from = reinterpret_cast<const float4*>(st + at);
    ScanHeld again;
    again.ask(notes, w, h, p, lane, nh, ng);
    float4 S[NH_W];
#pragma unroll
    for (int c = 0; c < NH_W; c++) S[c] = from[c * (NH_N / 4)];
    again.run(S, w.held, w.keep, reinterpret_cast<float4*>(to + at));
}
