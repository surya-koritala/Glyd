// A prompt's Mamba-2 scan in one launch, for every family with the kind (after delta.cu and nemotron.cu: their helpers and sizes).
//
// The chunked form (state-space duality) after state-spaces/mamba's ssd_chunk_state.py, ssd_bmm.py, ssd_chunk_scan.py and ssd_state_passing.py (Apache License 2.0, Copyright (c) 2024, Tri Dao, Albert Gu),
// as vLLM carries them (vllm/model_executor/layers/mamba/ops, Apache License 2.0): there too the products run on the tensor cores. Changed here: a block keeps its part of the state from the prompt's first
// token to its last, in its warps' accumulators, so no chunk's state and no C B^T goes to the GPU's memory and a chunk is short; and a factor that is no bf16 number goes in as two, its bf16 value and the
// bf16 value of what that leaves (split_bf16), so what feeds the state keeps about fp32's precision, as the gated delta rule's scan does (delta.cu).
//
// With a the running sum of A dt from the chunk's first token, S the state before it and x' = dt x, a chunk's outputs and the state after it are
//   y[t] = exp(a[t]) C[t] S + sum over s <= t of (C[t] . B[s]) exp(a[t] - a[s]) dt[s] x[s] + D x[t]
//   S    = exp(a[last]) S + sum over s of B[s] exp(a[last] - a[s]) x'[s].
#define SC_T 32               // tokens a chunk
#define SC_P 32               // channels a block, half a head's: the grid is nh x 2, 8 warps a block
#define SC_NS (2 * NH_N + 16)  // bytes a row of B or C, of x and of C B^T: 16 more than its values, so that the 16-byte pieces ldmatrix takes from eight rows lie in eight banks
#define SC_PS (2 * SC_P + 16)
#define SC_TS (2 * SC_T + 16)
// Dynamic shared memory: a chunk's inputs (C, B, x; dt as the 4 bytes that hold it) twice, one chunk's while the next one's are copied, then the pairs of S, of M (C B^T with its decays) and of the
// decayed x', and a, dt and dt exp(a[last] - a) of the chunk's tokens.
#define SC_B (SC_T * SC_NS)
#define SC_X (2 * SC_T * SC_NS)
#define SC_D (SC_X + SC_T * SC_PS)
#define SC_IN (SC_D + SC_T * 4)
#define SC_SH (2 * SC_IN)
#define SC_SL (SC_SH + NH_N * SC_PS)
#define SC_MH (SC_SL + NH_N * SC_PS)
#define SC_ML (SC_MH + SC_T * SC_TS)
#define SC_WH (SC_ML + SC_T * SC_TS)
#define SC_WL (SC_WH + SC_T * SC_PS)
#define SC_A (SC_WL + SC_T * SC_PS)
#define SC_SMEM (SC_A + 3 * SC_T * 4)  // 71,296 bytes

// 4 bytes global -> shared where ok
__device__ __forceinline__ void cp4(uint8_t* dst, const void* src, bool ok) {
    if (!ok) return;
#if defined(__HIP_PLATFORM_AMD__) || defined(GLYD_TURING)
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s_addr(dst)), "l"(src));
#endif
}
// two floats' pair: their bf16 values at `hi`, those of what they leave at `lo`
__device__ __forceinline__ void put_pair(uint8_t* hi, uint8_t* lo, float a, float b) { split_bf16(a, b, *reinterpret_cast<uint32_t*>(hi), *reinterpret_cast<uint32_t*>(lo)); }

// xc [n, cs]: the convolution's output (x of every head, B and C of every group); dtr [n, dts]: the dt columns; state fp32 [nh, 64, 128], read and written back; y [n, nh 64].
// Warp w has y's tokens 16 (w / 4) by channels 8 (w % 4) and the state's rows 16 w by all of the block's channels.
extern "C" __global__ void __launch_bounds__(256, 1) nh_scan(const bf16* xc, int cs, const bf16* dtr, int dts, const bf16* dt_bias, const bf16* A_log, const bf16* Dp, float* state, bf16* y, int n, int nh,
                                                               int ng, float dt_min) {
    extern __shared__ __align__(16) uint8_t scsh[];
    uint8_t* const sh = scsh;
    const int h = blockIdx.x, p0 = blockIdx.y * SC_P, g = h / (nh / ng), di = nh * NH_P, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r = lane >> 2, q = 2 * (lane & 3), l16 = lane & 15, mi = lane >> 4, r8 = lane & 7, mj = (lane >> 3) & 1;  // (a sum's rows r and r + 8, its columns q and q + 1; ldmatrix's rows and pieces)
    const int t16 = (warp >> 2) * 16, tc = warp & 3, i16 = warp * 16;
    const float Ah = -expf(b2f(A_log[h])), dtb = b2f(dt_bias[h]), Dh = b2f(Dp[h]);
    const int chunks = (n + SC_T - 1) / SC_T;
    float* const as = reinterpret_cast<float*>(sh + SC_A);  // [a], [dt], [dt exp(a[last] - a)]
    float* const st = state + ((size_t)h * NH_P + p0) * NH_N;

    // the state: rows i16 + r (+ 8), channels 8 p + q (+ 1)
    float s[4][4];
    auto put_state = [&]() {
#pragma unroll
        for (int p = 0; p < 4; p++)
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const int at = (i16 + r + 8 * k) * SC_PS + (8 * p + q) * 2;
                put_pair(sh + SC_SH + at, sh + SC_SL + at, s[p][2 * k], s[p][2 * k + 1]);
            }
    };
#pragma unroll
    for (int p = 0; p < 4; p++)
#pragma unroll
        for (int k = 0; k < 4; k++) s[p][k] = st[(8 * p + q + (k & 1)) * NH_N + i16 + r + 8 * (k >> 1)];
    put_state();

    // a chunk's rows of C, B and x, zeros past the prompt's end; its dt (a value lies at any even address: the 4 bytes that hold it)
    const uint64_t dta = reinterpret_cast<uint64_t>(dtr + h);
    auto fetch_dt = [&](int c) {
        const int t = c * SC_T + tid;
        cp4(sh + (c & 1) * SC_IN + SC_D + 4 * (tid & (SC_T - 1)), reinterpret_cast<const void*>((dta + (size_t)t * dts * 2) & ~(uint64_t)3), tid < SC_T && t < n);
    };
    auto fetch = [&](int c) {
        uint8_t* const to = sh + (c & 1) * SC_IN;
        for (int e = tid; e < SC_T * 32; e += 256) {
            const int t = c * SC_T + (e >> 5), k = e & 15;
            const bf16* row = xc + (size_t)(t < n ? t : 0) * cs + di + g * NH_N + 8 * k;
            cp16(s_addr(to + ((e & 16) ? 0 : SC_B) + (e >> 5) * SC_NS + 16 * k), (e & 16) ? row + ng * NH_N : row, t < n);
        }
        if (tid < SC_T * 4) {
            const int t = c * SC_T + (tid >> 2);
            cp16(s_addr(to + SC_X + (tid >> 2) * SC_PS + 16 * (tid & 3)), xc + (size_t)(t < n ? t : 0) * cs + h * NH_P + p0 + 8 * (tid & 3), t < n);
        }
        cp_commit();
    };
    // The place of a chunk's last token, whose sum of A dt is the whole chunk's. Where the prompt ends inside the chunk that is not the 32nd place: the places behind the last token add nothing, but the 32nd's sum is made of
    // other pairs than the last token's, which in 32 bits is another number, and in a head with sums in the tens of thousands tenths of a percent off as a factor.
    auto last_token = [&](int c) { return min(SC_T, n - c * SC_T) - 1; };
    // a chunk's running sums, by the first warp: a token past the end has a dt of 0
    auto sums = [&](int c) {
        if (warp != 0) return;
        const int t = c * SC_T + lane;
        const uint32_t w = *reinterpret_cast<const uint32_t*>(sh + (c & 1) * SC_IN + SC_D + 4 * lane);
        const float dt = t < n ? fmaxf(softplus_f(((dta + (size_t)t * dts * 2) & 2 ? bf2(w).y : bf2(w).x) + dtb), dt_min) : 0.f;
        float a = Ah * dt;
#pragma unroll
        for (int o = 1; o < SC_T; o <<= 1) {
            const float u = __shfl_up_sync(0xffffffffu, a, o);
            if (lane >= o) a += u;
        }
        as[lane] = a, as[SC_T + lane] = dt, as[2 * SC_T + lane] = expf(__shfl_sync(0xffffffffu, a, last_token(c)) - a) * dt;
    };
    fetch_dt(0);
    if (chunks > 1) fetch_dt(1);
    cp_commit();
    fetch(0);
    cp_wait<1>();
    __syncthreads();
    sums(0);
    for (int c = 0; c < chunks; c++) {
        const int t0 = c * SC_T;
        uint8_t* const in = sh + (c & 1) * SC_IN;
        cp_wait<0>();
        __syncthreads();  // (the chunk's inputs, its sums and the state's pair are in)
        if (c + 1 < chunks) {
            if (c + 2 < chunks) fetch_dt(c + 2);  // (this chunk's dt has been read: its place is free)
            fetch(c + 1);
        }
        // the warp's rows of C by 8 of B's rows, and by 8 channels of S, high and low parts
        float cb[4] = {0.f, 0.f, 0.f, 0.f}, oh[4] = {0.f, 0.f, 0.f, 0.f}, ol[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < NH_N / 16; k++) {
            uint32_t a[4], b[4];
            ldsm4(a, s_addr(in + (t16 + l16) * SC_NS + (2 * k + mi) * 16));
            ldsm4t(b, s_addr(sh + (mi ? SC_SL : SC_SH) + (16 * k + l16) * SC_PS + tc * 16));
            mma16816(oh, a, b[0], b[1]);
            mma16816(ol, a, b[2], b[3]);
            ldsm4(b, s_addr(in + SC_B + (8 * tc + r8) * SC_NS + (2 * k + mj) * 16));
            mma16816(cb, a, b[0], b[1]);
        }
        const float at[2] = {as[t16 + r], as[t16 + r + 8]}, last = as[last_token(c)];
        {
            const int s0 = 8 * tc + q;
            const float a0 = as[s0], a1 = as[s0 + 1], d0 = as[SC_T + s0], d1 = as[SC_T + s0 + 1];
#pragma unroll
            for (int k = 0; k < 2; k++) {
                const int t = t16 + r + 8 * k, m = t * SC_TS + s0 * 2;
                put_pair(sh + SC_MH + m, sh + SC_ML + m, s0 <= t ? cb[2 * k] * (expf(at[k] - a0) * d0) : 0.f, s0 + 1 <= t ? cb[2 * k + 1] * (expf(at[k] - a1) * d1) : 0.f);
            }
        }
#pragma unroll
        for (int e = tid; e < SC_T * SC_P / 2; e += 256) {
            const int t = e >> 4, w = t * SC_PS + (e & 15) * 4;
            const float2 x = bf2(*reinterpret_cast<const uint32_t*>(in + SC_X + w));
            const float f = as[2 * SC_T + t];
            put_pair(sh + SC_WH + w, sh + SC_WL + w, f * x.x, f * x.y);
        }
        __syncthreads();
        if (c + 1 < chunks) sums(c + 1);  // (nothing below reads this chunk's)

        // the outputs: the state's part and the chunk's own tokens'
        float mh[4] = {0.f, 0.f, 0.f, 0.f}, ml[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < SC_T / 16; k++) {
            if (16 * k > t16) continue;  // (later tokens')
            uint32_t a[4], b[4];
            ldsm4t(b, s_addr(in + SC_X + (16 * k + l16) * SC_PS + tc * 16));
            ldsm4(a, s_addr(sh + SC_MH + (t16 + l16) * SC_TS + (2 * k + mi) * 16));
            mma16816(mh, a, b[0], b[1]);
            ldsm4(a, s_addr(sh + SC_ML + (t16 + l16) * SC_TS + (2 * k + mi) * 16));
            mma16816(ml, a, b[0], b[1]);
        }
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const int t = t16 + r + 8 * k, p = 8 * tc + q;
            if (t0 + t >= n) continue;
            const float2 x = bf2(*reinterpret_cast<const uint32_t*>(in + SC_X + t * SC_PS + p * 2));
            const float e = expf(at[k]);
            *reinterpret_cast<uint32_t*>(y + (size_t)(t0 + t) * di + h * NH_P + p0 + p) =
                pack_bf16(fmaf(Dh, x.x, fmaf(e, oh[2 * k] + ol[2 * k], mh[2 * k] + ml[2 * k])), fmaf(Dh, x.y, fmaf(e, oh[2 * k + 1] + ol[2 * k + 1], mh[2 * k + 1] + ml[2 * k + 1])));
        }
        // the state after the chunk: what the chunk changes, summed from zero, and then added in one rounding to nearest. The tensor cores cut their sums off instead of rounding them: added to the state by them, a head that
        // keeps its state for tens of thousands of tokens would lose the same way with every chunk.
        const float el = expm1f(last);
        float up[4][4];
#pragma unroll
        for (int p = 0; p < 4; p++)
#pragma unroll
            for (int k = 0; k < 4; k++) up[p][k] = 0.f;
#pragma unroll
        for (int k = 0; k < SC_T / 16; k++) {
            uint32_t a[4], b[4];
            ldsm4t(a, s_addr(in + SC_B + (16 * k + r8 + 8 * mi) * SC_NS + (2 * warp + mj) * 16));
#pragma unroll
            for (int p = 0; p < 4; p++) {
                ldsm4t(b, s_addr(sh + (mi ? SC_WL : SC_WH) + (16 * k + l16) * SC_PS + p * 16));
                mma16816(up[p], a, b[0], b[1]);
                mma16816(up[p], a, b[2], b[3]);
            }
        }
#pragma unroll
        for (int p = 0; p < 4; p++)
#pragma unroll
            for (int k = 0; k < 4; k++) s[p][k] += fmaf(s[p][k], el, up[p][k]);
        if (c + 1 < chunks) put_state();
    }
#pragma unroll
    for (int p = 0; p < 4; p++)
#pragma unroll
        for (int k = 0; k < 4; k++) st[(8 * p + q + (k & 1)) * NH_N + i16 + r + 8 * (k >> 1)] = s[p][k];
}
