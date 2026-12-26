// A prompt's Mamba-2 scan on Hopper (sm_90a) in three launches, the prompt's chunks beside one another, by wgmma. Included by engine.cu after dense_hopper.cu (whose lists of registers it takes, and fold.cu's fences) and
// nemotron.cu (the sizes); src/kern/mamba2.rs `ScanParts` launches it.
//
// After vLLM's scan of a prompt (vllm/model_executor/layers/mamba/ops: ssd_combined.py, ssd_chunk_state.py, ssd_state_passing.py, ssd_bmm.py and ssd_chunk_scan.py; Apache License 2.0, Copyright contributors to the vLLM
// project), itself adapted from state-spaces/mamba's kernels (https://github.com/state-spaces/mamba, Apache License 2.0, Copyright (c) 2024, Tri Dao, Albert Gu). Taken from it: chunks of 128 tokens whose own changes of the
// state are made all at once, a launch that then carries the state from chunk to chunk, and one that makes all chunks' outputs at once from the states before them. Changed here: the running sums of A dt are made where they
// are used and the products C B^T in the block that multiplies by them, so that three launches do what five did and neither goes through the GPU's memory; C B^T with its decays goes from the registers it was summed in
// straight back in as the next product's left factor; a factor that is no bf16 number goes in as two, its bf16 value and the bf16 value of what that leaves (split_bf16), as in scan.cu; and a decay between two tokens is a
// power of two times two factors near one (`Tokens`), so that no difference of two long sums is taken.
//
// With a the running sum of A dt from the chunk's first token, S the state before it and x' = dt x, a chunk's outputs and the state after it are
//   y[t] = exp(a[t]) C[t] S + sum over s <= t of (C[t] . B[s]) exp(a[t] - a[s]) dt[s] x[s] + D x[t]
//   S    = exp(a[last]) S + sum over s of B[s] exp(a[last] - a[s]) x'[s].
//
// Between the launches the states [chunks, nh, 128 states, 64 channels] take 4 bytes a value: first a chunk's change in fp32, then in its place the state before the chunk as two bf16s, eight channels' values and after them
// what those leave. Every operand in shared memory lies in rows of 128 bytes as wgmma's 128-byte swizzle has them.

namespace sh {
constexpr int T = NH_L;                    // tokens a chunk
constexpr int PLANE = T * 128;             // bytes of 128 rows of 128: 128 tokens by 64 states of B or C, 128 tokens by a head's channels, or 128 states by those
constexpr int AHEAD_SHARED = 4 * PLANE;    // (src/kern/mamba2.rs `PARTS_SHARED`) B in halves of its states, then dt x with its decay in two parts
constexpr int OUTS_SHARED = 7 * PLANE;     // (there too) C and B in halves of their states, x, then the state in two parts; once that is read, the chunk's `Tokens` are in its place
static_assert(NH_L == 128 && NH_N == 128 && NH_P == 64 && AHEAD_SHARED == 65536 && OUTS_SHARED == 114688);

// exp(a[t] - a[s]) dt[s] for t >= s is pow2(whole[t] - whole[s]) up[t] down[s]: a in units of ln 2 is a whole number and a rest of at most a half, up = 2^rest and down = 2^-rest dt. A token past the prompt's end has a dt of 0.
struct Tokens {
    float down[T], up[T];
    int whole[T];
};
__device__ __forceinline__ float pow2(int e) { return __int_as_float(max(127 + e, 0) << 23); }  // (e <= 0; 0 below the smallest normal number)

// 128 bytes a row: the 16-byte pieces of eight rows in a row lie exchanged, by their address
__device__ __forceinline__ uint32_t swizzled(uint32_t at) { return at ^ ((at >> 3) & 0x70); }

// 16 bytes of a chunk's token t (of the m it has: zeros past them) from rows `width` values apart, whose first is at `row0`. (A piece a thread copies lies whole KBs behind its last one: their exchange is the same.)
__device__ __forceinline__ void copy_of(uint32_t to, const bf16* row0, int width, int t, int m) { cp16(to, row0 + (int64_t)min(t, m - 1) * width, t < m); }

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
__device__ __forceinline__ void commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void shown() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }  // what this thread wrote to shared memory is there for wgmma after the next barrier
// d [64, 64] += a b over 16 of the inner dimension, both in shared memory: a matrix's rows of 128 bytes run along its outer dimension (OUTER) or along the inner one
constexpr int INNER = 0, OUTER = 1;
template <int A, int B> __device__ __forceinline__ void mul64(float (&d)[32], uint64_t a, uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" DH_RA "}, %32, %33, 1, 1, 1, %34, %35;\n" : DH_DA : "l"(a), "l"(b), "n"(A), "n"(B));
}
// d [64, 64] += a b over 16 of the inner dimension: `a` in registers, `b` in shared memory, its rows of 128 bytes along its outer dimension
__device__ __forceinline__ void mul64(float (&d)[32], const uint32_t (&a)[4], uint64_t b) {
    asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {" DH_RA "}, {%32, %33, %34, %35}, %36, 1, 1, 1, 1;\n" : DH_DA : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
}
// The registers of products that run are neither read nor moved before the wait.
template <int N> __device__ __forceinline__ void keep(float (&d)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) asm volatile("" : "+f"(d[i])::"memory");
}
__device__ __forceinline__ void keep(uint32_t (&a)[2][4]) {
#pragma unroll
    for (int i = 0; i < 8; i++) asm volatile("" : "+r"(a[i >> 2][i & 3])::"memory");
}

// The running sums of one head's A dt over the chunk's `m` tokens from dtr on (rows dts apart), by one warp: lane l has tokens l, 32 + l, 64 + l and 96 + l. Sums in 64 bits: a token's place among whole numbers and the rest
// beside it are then as exact as one step alone. The steepest heads of a release have an A of e^10 and lose e^-20,000 and more at one token; nothing is left behind a step of e^-1,000 either, so a step is held at that,
// and a chunk's sum is always a whole number that an int has room for. The sum itself has no limit: behind one it would stand still, and the tokens there would keep all of one another.
struct Sums {
    static constexpr double MOST = -1000.;
    float dt[4];
    double a[4], last;
    __device__ __forceinline__ void read(const bf16* dtr, int dts, int m, int lane) {
#pragma unroll
        for (int i = 0; i < 4; i++) dt[i] = 32 * i + lane < m ? b2f(dtr[(size_t)(32 * i + lane) * dts]) : 0.f;
    }
    __device__ __forceinline__ void add(float A, float bias, float dt_min, int m, int lane) {
        last = 0.;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            dt[i] = 32 * i + lane < m ? fmaxf(softplus_f(dt[i] + bias), dt_min) : 0.f;
            double v = fmax((double)A * (double)dt[i], MOST);
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const double u = __shfl_up_sync(0xffffffffu, v, o);
                if (lane >= o) v += u;
            }
            a[i] = last + v;
            last = __shfl_sync(0xffffffffu, a[i], 31);
        }
    }
    __device__ __forceinline__ void write(Tokens* to, int lane) const {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const double v = a[i] * 1.4426950408889634, w = rint(v);
            const float rest = (float)(v - w);
            const int t = 32 * i + lane;
            to->whole[t] = (int)w, to->up[t] = exp2f(rest), to->down[t] = exp2f(-rest) * dt[i];
        }
    }
};
#endif
}  // namespace sh

// What each chunk of 128 tokens adds to the state of each head, from nothing: a block a head and chunk (grid nh by chunks), a warpgroup half of the states. xc [n, cs]: the convolution's output (x of every head, B and C of every
// group); dtr [n, dts]: the dt columns; to `st` the change fp32 [128, 64], to `last` [chunks, nh] the chunk's whole sum of A dt.
extern "C" __global__ void __launch_bounds__(256, 1) nh_scan_ahead(const bf16* xc, int cs, const bf16* dtr, int dts, const bf16* dt_bias, const bf16* A_log, float* st, float* last, int n, int nh, int ng, float dt_min) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    using namespace sh;
    extern __shared__ __align__(128) uint8_t ahead_sm[];
    __shared__ Tokens tok;
    const uint32_t base = s_addr(ahead_sm), xh = base + 2 * PLANE, xl = xh + PLANE;
    const int h = blockIdx.x, c = blockIdx.y, g = h / (nh / ng), di = nh * NH_P, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = tid >> 7;
    const int t0 = c * T, m = min(n - t0, T);
    const bf16* const rows = xc + (size_t)t0 * cs;
    {
        const int k = tid & 15;
        const uint32_t to = swizzled(base + (k >> 3) * PLANE + (tid >> 4) * 128 + (k & 7) * 16);
#pragma unroll
        for (int i = 0; i < T / 16; i++) copy_of(to + 2048 * i, rows + di + g * NH_N + 8 * k, cs, 16 * i + (tid >> 4), m);
    }
    cp_commit();
    uint4 x[4];  // (eight channels of one token each)
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int t = 32 * i + (tid >> 3);
        x[i] = t < m ? *reinterpret_cast<const uint4*>(rows + (int64_t)t * cs + h * NH_P + 8 * (tid & 7)) : make_uint4(0, 0, 0, 0);
    }
    if (warp == 0) {
        Sums s;
        s.read(dtr + (size_t)t0 * dts + h, dts, m, lane);
        s.add(-expf(b2f(A_log[h])), b2f(dt_bias[h]), dt_min, m, lane);
        s.write(&tok, lane);
        if (lane == 0) last[(size_t)c * nh + h] = (float)s.last;
    }
    __syncthreads();
    const int whole = tok.whole[T - 1];
    const float up = tok.up[T - 1];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int t = 32 * i + (tid >> 3);
        const uint32_t at = t * 128 + (tid & 7) * 16;
        const float f = pow2(whole - tok.whole[t]) * (up * tok.down[t]);
        const uint32_t w[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
        uint32_t hi[4], lo[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float2 v = bf2(w[j]);
            split_bf16(f * v.x, f * v.y, hi[j], lo[j]);
        }
        *reinterpret_cast<uint4*>(ahead_sm + (swizzled(xh + at) - base)) = make_uint4(hi[0], hi[1], hi[2], hi[3]);
        *reinterpret_cast<uint4*>(ahead_sm + (swizzled(xl + at) - base)) = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    }
    cp_wait<0>();
    shown();
    __syncthreads();
    float d[32];
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] = 0.f;
    const uint64_t b = glib::sw128_desc(base + wg * PLANE), bh = glib::sw128_desc(xh), bl = glib::sw128_desc(xl);
    keep(d);
    for (int k = 0; 16 * k < m; k++) {
        glib::wg_fence();
        mul64<OUTER, OUTER>(d, b + k * (2048 >> 4), bh + k * (2048 >> 4));
        mul64<OUTER, OUTER>(d, b + k * (2048 >> 4), bl + k * (2048 >> 4));
    }
    commit();
    glib::wg_wait<0>();
    keep(d);
    float* const to = st + ((size_t)c * nh + h) * (NH_N * NH_P) + (warp * 16 + (lane >> 2)) * NH_P + 2 * (lane & 3);
#pragma unroll
    for (int j = 0; j < NH_P / 8; j++)
#pragma unroll
        for (int k = 0; k < 2; k++) *reinterpret_cast<float2*>(to + 8 * k * NH_P + 8 * j) = make_float2(d[4 * j + 2 * k], d[4 * j + 2 * k + 1]);
#else
    __trap();
#endif
}

// The state from chunk to chunk: a thread eight channels of one of the 128 states of a head (grid nh by 4 of 256 threads). Reads the state before the prompt, state fp32 [nh, 64, 128], and leaves the state after it there; in `st`
// each chunk's change makes room for the state before the chunk in two parts. The change is added in one rounding to nearest, as in scan.cu.
extern "C" __global__ void __launch_bounds__(256, 1) nh_scan_states(float* st, const float* last, float* state, int n, int nh) {
    const int h = blockIdx.x, i = blockIdx.y * 32 + (threadIdx.x >> 3), j = threadIdx.x & 7, chunks = (n + NH_L - 1) / NH_L;
    float* const from = state + ((size_t)h * NH_P + 8 * j) * NH_N + i;
    float s[8];
#pragma unroll
    for (int v = 0; v < 8; v++) s[v] = from[v * NH_N];
    constexpr int AHEAD = 4;  // (chunks read at once)
    for (int c0 = 0; c0 < chunks; c0 += AHEAD) {
        float4 u[AHEAD][2];
        float el[AHEAD];
#pragma unroll
        for (int b = 0; b < AHEAD; b++) {
            const size_t c = min(c0 + b, chunks - 1);
            const float4* const p = reinterpret_cast<const float4*>(st + (c * nh + h) * (NH_N * NH_P) + i * NH_P + 8 * j);
            u[b][0] = p[0], u[b][1] = p[1], el[b] = last[c * nh + h];
        }
#pragma unroll
        for (int b = 0; b < AHEAD; b++) {
            if (c0 + b >= chunks) break;
            uint32_t hi[4], lo[4];
#pragma unroll
            for (int v = 0; v < 4; v++) split_bf16(s[2 * v], s[2 * v + 1], hi[v], lo[v]);
            uint4* const p = reinterpret_cast<uint4*>(st + ((size_t)(c0 + b) * nh + h) * (NH_N * NH_P) + i * NH_P + 8 * j);
            p[0] = make_uint4(hi[0], hi[1], hi[2], hi[3]), p[1] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            const float e = expm1f(el[b]);
            const float up[8] = {u[b][0].x, u[b][0].y, u[b][0].z, u[b][0].w, u[b][1].x, u[b][1].y, u[b][1].z, u[b][1].w};
#pragma unroll
            for (int v = 0; v < 8; v++) s[v] += fmaf(s[v], e, up[v]);
        }
    }
#pragma unroll
    for (int v = 0; v < 8; v++) from[v * NH_N] = s[v];
}

// The outputs y [n, nh 64] of each chunk and head from the state before it (grid nh by chunks). A warp has eight early tokens and eight late ones, 8 w and 8 (15 - w) on, so that all have as many tokens before theirs to add.
extern "C" __global__ void __launch_bounds__(256, 2) nh_scan_outs(const bf16* xc, int cs, const bf16* dtr, int dts, const bf16* dt_bias, const bf16* A_log, const bf16* Dp, const float* st, bf16* y, int n, int nh, int ng,
                                                                    float dt_min) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    using namespace sh;
    extern __shared__ __align__(128) uint8_t outs_sm[];
    const uint32_t base = s_addr(outs_sm), cm = base, bm = cm + 2 * PLANE, xm = bm + 2 * PLANE, sm = xm + PLANE;
    static_assert(sizeof(Tokens) <= 2 * PLANE);
    Tokens* const tok = reinterpret_cast<Tokens*>(outs_sm + 5 * PLANE);
    const int h = blockIdx.x, c = blockIdx.y, g = h / (nh / ng), di = nh * NH_P, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wg = tid >> 7, r = lane >> 2, q = 2 * (lane & 3);
    const int t0 = c * T, m = min(n - t0, T);
    const bf16* const rows = xc + (size_t)t0 * cs;
    const auto group = [](int p) { return p & 1 ? 15 - (p >> 1) : p >> 1; };  // (the eight tokens at eight rows p of the products)
    {
        const float* const from = st + ((size_t)c * nh + h) * (NH_N * NH_P) + 8 * tid;
        const uint32_t to = swizzled(sm + 16 * tid);
#pragma unroll
        for (int i = 0; i < NH_N / 32; i++) cp16(to + 4096 * i, from + 2048 * i, true), cp16(to + PLANE + 4096 * i, from + 2048 * i + 4, true);
        const int k = tid & 15, p = tid >> 4;
        const uint32_t at = (k >> 3) * PLANE + p * 128 + (k & 7) * 16, toc = swizzled(cm + at), tob = swizzled(bm + at);
        const bf16* const b = rows + di + g * NH_N + 8 * k;
#pragma unroll
        for (int i = 0; i < T / 16; i++) {
            copy_of(toc + 2048 * i, b + ng * NH_N, cs, 8 * group(2 * i + (p >> 3)) + (p & 7), m);
            copy_of(tob + 2048 * i, b, cs, 16 * i + p, m);
        }
        const uint32_t tox = swizzled(xm + 16 * tid);
#pragma unroll
        for (int i = 0; i < T / 32; i++) copy_of(tox + 4096 * i, rows + h * NH_P + 8 * (tid & 7), cs, 32 * i + (tid >> 3), m);
    }
    cp_commit();
    Sums s;
    if (warp == 0) s.read(dtr + (size_t)t0 * dts + h, dts, m, lane);
    cp_wait<0>();
    shown();
    __syncthreads();
    // C S, and C B^T by the chunk's first 64 tokens; meanwhile the first warp adds up A dt
    float d[32], cb[32];
    const auto row = [&](int k) { return glib::sw128_desc(cm + (k >> 2) * PLANE + wg * (PLANE / 2)) + 2 * (k & 3); };
    const auto by_half = [&](int half) {
#pragma unroll
        for (int i = 0; i < 32; i++) cb[i] = 0.f;
        keep(cb);
        glib::wg_fence();
#pragma unroll
        for (int k = 0; k < NH_N / 16; k++) mul64<INNER, INNER>(cb, row(k), glib::sw128_desc(bm + (k >> 2) * PLANE + half * (PLANE / 2)) + 2 * (k & 3));
    };
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] = 0.f;
    keep(d);
    by_half(0);
#pragma unroll
    for (int k = 0; k < NH_N / 16; k++) mul64<INNER, OUTER>(d, row(k), glib::sw128_desc(sm + k * 2048)), mul64<INNER, OUTER>(d, row(k), glib::sw128_desc(sm + PLANE + k * 2048));
    commit();
    if (warp == 0) s.add(-expf(b2f(A_log[h])), b2f(dt_bias[h]), dt_min, m, lane);
    glib::wg_wait<0>();
    keep(d), keep(cb);
    __syncthreads();  // (both warpgroups have read the state: its place is free)
    if (warp == 0) s.write(tok, lane);
    __syncthreads();
    // this lane's two tokens
    const int of[2] = {group(2 * warp), group(2 * warp + 1)}, t[2] = {8 * of[0] + r, 8 * of[1] + r}, whole[2] = {tok->whole[t[0]], tok->whole[t[1]]};
    const float up[2] = {tok->up[t[0]], tok->up[t[1]]}, all[2] = {pow2(whole[0]) * up[0], pow2(whole[1]) * up[1]};
#pragma unroll
    for (int i = 0; i < 32; i++) d[i] *= all[(i >> 1) & 1];
    // M = C B^T with its decays, 16 tokens after 16, by x: a tile's factors are made while the one before multiplies, and beside the fourth tile C B^T by the other 64 tokens
    uint32_t M[2][2][4];
    const auto factors = [&](int k) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int j = 2 * k + e, s0 = 8 * j + q;
            const float* const v = &cb[4 * (j & 7)];
            const float2 down = *reinterpret_cast<const float2*>(&tok->down[s0]);
            const int2 w = *reinterpret_cast<const int2*>(&tok->whole[s0]);
#pragma unroll
            for (int b = 0; b < 2; b++) {
                uint32_t hi = 0, lo = 0;
                if (j <= of[b]) {  // (later tokens add nothing)
                    const float v0 = v[2 * b] * (up[b] * down.x) * pow2(whole[b] - w.x), v1 = v[2 * b + 1] * (up[b] * down.y) * pow2(whole[b] - w.y);
                    split_bf16(s0 <= t[b] ? v0 : 0.f, s0 + 1 <= t[b] ? v1 : 0.f, hi, lo);
                }
                M[k & 1][0][2 * e + b] = hi, M[k & 1][1][2 * e + b] = lo;
            }
        }
    };
    const int tiles = min(wg == 0 ? 8 : 6, (m + 15) / 16);  // (the second warpgroup's last token is the 96th)
    factors(0);
#pragma unroll
    for (int k = 0; k < T / 16; k++) {
        if (k >= tiles) break;
        if (k == 4) factors(4);
        const uint64_t x = glib::sw128_desc(xm + k * 2048);
        keep(d), keep(M[k & 1]);
        glib::wg_fence();
        mul64(d, M[k & 1][0], x), mul64(d, M[k & 1][1], x);
        commit();
        if (k + 1 < tiles) {
            if (k == 3) by_half(1), commit();
            else factors(k + 1);
        }
        glib::wg_wait<0>();
        keep(d), keep(M[k & 1]);
        if (k == 3) keep(cb);
    }
    const float D = b2f(Dp[h]);
#pragma unroll
    for (int b = 0; b < 2; b++) {
        if (t[b] >= m) continue;
        bf16* const to = y + (size_t)(t0 + t[b]) * di + h * NH_P + q;
#pragma unroll
        for (int j = 0; j < NH_P / 8; j++) {
            const float2 x = bf2(*reinterpret_cast<const uint32_t*>(outs_sm + (swizzled(xm + t[b] * 128 + 16 * j) - base) + 2 * q));
            *reinterpret_cast<uint32_t*>(to + 8 * j) = pack_bf16(fmaf(D, x.x, d[4 * j + 2 * b]), fmaf(D, x.y, d[4 * j + 2 * b + 1]));
        }
    }
#else
    __trap();
#endif
}
