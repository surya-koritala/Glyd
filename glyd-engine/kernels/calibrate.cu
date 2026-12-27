// Calibrated rounding of a block layout's matrices (included by engine.cu after steps.h; src/calibrate.rs): the codes of a matrix W [r, c] chosen so that the products of the inputs a corpus gave it
// change least, column by column, each column's error made up for in the columns not rounded yet (GPTQ: Frantar and others, 2022; the scales a run of 32 as the packer's `fit_scale` fits them).
//
// H [c, c] (fp32, row by row): the sums of products of the inputs' columns. It is factored in place, from its last column to its first, as H = V V^T with V upper triangular, so an error d of a row of
// W costs d H d^T = |d V|^2, and entry j of d V takes only the errors of columns up to j. A row's sums S = d V over the columns already rounded lie in a buffer of the row's; the best value left for
// column j is W[j] + (S V^-1)[j] over the columns of its step, and no inverse of the whole of H is needed.
//
// The steps are of CAL_STEP columns, two runs. cal_tiles_*: C [m, n] += or -= the sum over k of A(i, k) B(j, k) in tiles of 128 x 128, the products everything large here is made of. cal_diag: a
// step's own block of H factored, and its inverse. cal_panel: the rows of H above it. cal_round: a step's columns of every row given codes, scales and errors (cal_round_rows: a row layout's). The others move and scale H.

#define CAL_STEP 64
#define CAL_TILE 128
#define CAL_KS 16  // terms of the sum a block stages at a time

// A factor of cal_tiles: 128 places by CAL_KS terms, staged as s[k][place]. A place is a column of a matrix whose rows are the terms, or a row of one whose columns are.
template <typename T>
struct CalByColumn {
    const T* x;
    size_t ld;
    __device__ __forceinline__ void stage(float* s, int p0, int pn, int k0, int kn) const {
        const int t = threadIdx.y * 32 + threadIdx.x, k = t >> 5, p = 4 * (t & 31);  // (512 threads: 16 terms of 32 fours of places)
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (k < kn && p0 + p < pn) v = four(x + (size_t)(k0 + k) * ld + p0 + p);
        *reinterpret_cast<float4*>(s + k * CAL_TILE + p) = v;
    }
    __device__ __forceinline__ static float4 four(const float* q) { return *reinterpret_cast<const float4*>(q); }
    __device__ __forceinline__ static float4 four(const bf16* q) {
        const uint2 w = *reinterpret_cast<const uint2*>(q);
        return make_float4(cal_lo(w.x), cal_hi(w.x), cal_lo(w.y), cal_hi(w.y));
    }
    __device__ __forceinline__ static float cal_lo(unsigned w) { return __uint_as_float(w << 16); }
    __device__ __forceinline__ static float cal_hi(unsigned w) { return __uint_as_float(w & 0xFFFF0000u); }
};
template <typename T>
struct CalByRow {
    const T* x;
    size_t ld;
    __device__ __forceinline__ void stage(float* s, int p0, int pn, int k0, int kn) const {
        const int t = threadIdx.y * 32 + threadIdx.x, p = t >> 2, k = 4 * (t & 3);  // (128 places of 4 fours of terms)
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (p0 + p < pn && k < kn) v = CalByColumn<T>::four(x + (size_t)(p0 + p) * ld + k0 + k);
        s[k * CAL_TILE + p] = v.x;
        s[(k + 1) * CAL_TILE + p] = v.y;
        s[(k + 2) * CAL_TILE + p] = v.z;
        s[(k + 3) * CAL_TILE + p] = v.w;
    }
};

// Tile (blockIdx.y, blockIdx.x) of C [m, n]: a thread's 8 rows by 4 columns of it. `upper`: the tiles under the diagonal are left. `add`: into what C holds, times `sign`; else C is the sum. K a multiple of
// 4, and n too.
template <class A, class B>
__device__ __forceinline__ void cal_tiles(const A& a, const B& b, float* C, size_t ldc, int m, int n, int K, float sign, bool add, bool upper) {
    __shared__ __align__(16) float as[CAL_KS * CAL_TILE], bs[CAL_KS * CAL_TILE];
    if (upper && blockIdx.x < blockIdx.y) return;
    const int i0 = blockIdx.y * CAL_TILE, j0 = blockIdx.x * CAL_TILE, i = 8 * threadIdx.y, j = 4 * threadIdx.x;
    float4 c[8];
#pragma unroll
    for (int q = 0; q < 8; q++) c[q] = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k0 = 0; k0 < K; k0 += CAL_KS) {
        const int kn = min(CAL_KS, K - k0);
        __syncthreads();  // (the last terms are read)
        a.stage(as, i0, m, k0, kn);
        b.stage(bs, j0, n, k0, kn);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < CAL_KS; k++) {
            const float4 a0 = *reinterpret_cast<const float4*>(as + k * CAL_TILE + i), a1 = *reinterpret_cast<const float4*>(as + k * CAL_TILE + i + 4), b4 = *reinterpret_cast<const float4*>(bs + k * CAL_TILE + j);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int q = 0; q < 8; q++) {
                c[q].x = fmaf(av[q], b4.x, c[q].x);
                c[q].y = fmaf(av[q], b4.y, c[q].y);
                c[q].z = fmaf(av[q], b4.z, c[q].z);
                c[q].w = fmaf(av[q], b4.w, c[q].w);
            }
        }
    }
    if (j0 + j >= n) return;
#pragma unroll
    for (int q = 0; q < 8; q++) {
        if (i0 + i + q >= m) continue;
        float4* o = reinterpret_cast<float4*>(C + (size_t)(i0 + i + q) * ldc + j0 + j);
        float4 v = add ? *o : make_float4(0.f, 0.f, 0.f, 0.f);
        v.x = fmaf(sign, c[q].x, v.x);
        v.y = fmaf(sign, c[q].y, v.y);
        v.z = fmaf(sign, c[q].z, v.z);
        v.w = fmaf(sign, c[q].w, v.w);
        *o = v;
    }
}

// H [c, c] += X^T X on and above its diagonal's tiles, for X [n, c] (bf16): grid (ceil(c / 128), ceil(c / 128)), blocks (32, 16).
extern "C" __global__ void __launch_bounds__(512) cal_gram(const bf16* X, int n, int c, float* H) {
    const CalByColumn<bf16> x = {X, (size_t)c};
    // (rows past the last whole four are zeros the caller wrote: the sum's terms come by fours only in the other form)
    cal_tiles(x, x, H, c, c, c, n, 1.f, true, true);
}
// S [r, c] at its columns j0 on += D V: D [r, K] fp32 rows `c` apart, V [K, n] fp32 rows `c` apart (a step's or several's rows of the factor).
extern "C" __global__ void __launch_bounds__(512) cal_carry(const float* D, const float* V, int r, int n, int K, int c, float* S) {
    const CalByRow<float> d = {D, (size_t)c};
    const CalByColumn<float> v = {V, (size_t)c};
    cal_tiles(d, v, S, c, r, n, K, 1.f, true, false);
}
// C [m, n] -= P Q^T, for P [m, K] and Q [n, K] of the factor (rows `c` apart): `upper` for the square before a step, all of the tiles for a step's own columns.
extern "C" __global__ void __launch_bounds__(512) cal_downdate(const float* P, const float* Q, int m, int n, int K, int c, float* C, int upper) {
    const CalByRow<float> p = {P, (size_t)c}, q = {Q, (size_t)c};
    cal_tiles(p, q, C, c, m, n, K, -1.f, true, upper != 0);
}
// Y [t, r] = X W^T (fp32) for X [t, c] and W [r, c] in bf16: an expert's first products, whose activations its second matrix's inputs are.
extern "C" __global__ void __launch_bounds__(512) cal_products(const bf16* X, const bf16* W, int t, int r, int c, float* Y) {
    const CalByRow<bf16> x = {X, (size_t)c}, w = {W, (size_t)c};
    cal_tiles(x, w, Y, r, t, r, c, 1.f, false, false);
}

// out [n] (bf16) = y [n] (fp32), n a multiple of 4: grid (ceil(n / 1024)), 256 threads.
extern "C" __global__ void cal_narrow(const float* y, int n, bf16* out) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= n) return;
    const float4 v = *reinterpret_cast<const float4*>(y + i);
    out[i] = f2b(v.x);
    out[i + 1] = f2b(v.y);
    out[i + 2] = f2b(v.z);
    out[i + 3] = f2b(v.w);
}

// out [t][] = the rows ids[t] of x, c wide: grid (ceil(c / 512), n), 128 threads.
extern "C" __global__ void cal_rows(const bf16* x, const int* ids, int c, bf16* out) {
    const int j = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (j < c) *reinterpret_cast<uint2*>(out + (size_t)blockIdx.y * c + j) = *reinterpret_cast<const uint2*>(x + (size_t)ids[blockIdx.y] * c + j);
}

// The diagonal of H into d: grid (ceil(c / 256)), 256 threads.
extern "C" __global__ void cal_diagonal(const float* H, int c, float* d) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < c) d[i] = H[(size_t)i * c + i];
}
// H over its diagonal times f, the same under it, its diagonal d: grid (ceil(c / 256), c), 256 threads.
extern "C" __global__ void cal_even(float* H, int c, float f, const float* d) {
    const int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= c || j < i) return;
    const float v = i == j ? d[i] : H[(size_t)i * c + j] * f;
    H[(size_t)i * c + j] = v;
    H[(size_t)j * c + i] = v;
}
// Runs a and b of 32 rows of H [c, c] exchanged, or, `columns`, of 32 columns: grid (ceil(c / 256), 32), 256 threads.
extern "C" __global__ void cal_swap(float* H, int c, int a, int b, int columns) {
    const int l = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= c) return;
    float* p = columns ? H + (size_t)j * c + 32 * a + l : H + (size_t)(32 * a + l) * c + j;
    float* q = columns ? H + (size_t)j * c + 32 * b + l : H + (size_t)(32 * b + l) * c + j;
    const float v = *p;
    *p = *q;
    *q = v;
}

// The step's own block of H at b0 (CAL_STEP square, its upper half read) factored from its last column, a = v v^T, in fp64; v written in its place and u = v^-1 into U [CAL_STEP][CAL_STEP], both with zeros
// under the diagonal. `bad` counts the columns whose square was not positive. One block, CAL_STEP threads: a thread a row of a, and a column of u.
extern "C" __global__ void __launch_bounds__(64) cal_diag(float* H, int c, int b0, float* U, int* bad) {
    __shared__ double a[CAL_STEP][CAL_STEP];
    const int t = threadIdx.x;
    for (int j = 0; j < CAL_STEP; j++) a[t][j] = j >= t ? (double)H[(size_t)(b0 + t) * c + b0 + j] : 0.0;
    __syncthreads();
    for (int j = CAL_STEP - 1; j >= 0; j--) {
        if (t == j) {
            const double d = a[j][j];
            if (!(d > 0.0)) atomicAdd(bad, 1);
            a[j][j] = d > 0.0 ? sqrt(d) : 1.0;
        }
        __syncthreads();
        if (t < j) a[t][j] /= a[j][j];
        __syncthreads();
        for (int l = t; l < j; l++) a[t][l] -= a[t][j] * a[l][j];
        __syncthreads();
    }
    for (int j = 0; j < CAL_STEP; j++) H[(size_t)(b0 + t) * c + b0 + j] = (float)a[t][j];
    double u[CAL_STEP];
    for (int i = CAL_STEP - 1; i >= 0; i--) {
        if (i > t) {
            u[i] = 0.0;
            continue;
        }
        double s = i == t ? 1.0 : 0.0;
        for (int m = i + 1; m <= t; m++) s -= a[i][m] * u[m];
        u[i] = s / a[i][i];
    }
    for (int i = 0; i < CAL_STEP; i++) U[i * CAL_STEP + t] = (float)u[i];
}

// The rows of H above the step at b0, its columns times u^T: the factor's rows there. Grid (ceil(b0 / 8)), 256 threads: a warp a row.
extern "C" __global__ void __launch_bounds__(256) cal_panel(float* H, int c, int b0, const float* U) {
    __shared__ float h[8][CAL_STEP];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, i = blockIdx.x * 8 + w;
    if (i >= b0) return;  // (a warp's: i is the same for its lanes)
    float* p = H + (size_t)i * c + b0;
    h[w][lane] = p[lane];
    h[w][lane + 32] = p[lane + 32];
    __syncwarp();
#pragma unroll
    for (int q = 0; q < 2; q++) {
        const int k = lane + 32 * q;
        float s = 0.f;
        for (int l = k; l < CAL_STEP; l++) s = fmaf(h[w][l], U[k * CAL_STEP + l], s);
        p[k] = s;
    }
}

// A run's sum of products over a warp, x and y a lane's one value each, in the order of the packer's `run_dot`: eight lanes of four terms, added in a tree. No product is fused into a sum: the packer's are not.
__device__ __forceinline__ float cal_dot(float x, float y) {
    const float p = __fmul_rn(x, y);
    float s = __fadd_rn(0.f, p);
    s = __fadd_rn(s, __shfl_sync(0xffffffffu, p, (threadIdx.x & 31) + 8 & 31));
    s = __fadd_rn(s, __shfl_sync(0xffffffffu, p, (threadIdx.x & 31) + 16 & 31));
    s = __fadd_rn(s, __shfl_sync(0xffffffffu, p, (threadIdx.x & 31) + 24 & 31));
    // (lanes 0 to 7 hold the eight sums)
    s = __shfl_sync(0xffffffffu, s, threadIdx.x & 7);
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
    s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
    return __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
}
__device__ __forceinline__ float cal_code(float x, float s, float lo, float hi) { return rintf(fminf(fmaxf(x / s, lo), hi)); }
// `fit_scale` (glyd-gpu/src/pack.rs) of a warp's run, a value a lane, the codes from lo to q: the scale, 0 where there is none.
__device__ __forceinline__ float cal_fit(float w, float q, float lo) {
    // (the largest weight, the first of equals: by the fewest lanes away from 0)
    float m = fabsf(w);
#pragma unroll
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    const unsigned at = __ballot_sync(0xffffffffu, fabsf(w) == m);
    const float peak = __shfl_sync(0xffffffffu, w, __ffs(at) - 1);
    float s = 0.f, least = INFINITY;
#pragma unroll
    for (int e = 0; e < 2; e++) {
        const float end = (peak < 0.f) == (e == 0) ? lo : q, sg = end < 0.f ? -0.3f : 0.3f;
        for (int i = -3; i <= 3; i++) {
            const float near = cal_code(w, peak / __fadd_rn(end, __fmul_rn(sg, (float)i)), lo, q);
            const float c = b2f(f2b(cal_dot(w, near) / cal_dot(near, near)));
            const unsigned bits = __float_as_uint(c) & 0x7FFFFFFFu;
            if (bits == 0 || bits >= 0x7F800000u) continue;  // (the same on every lane)
            const float off = __fsub_rn(__fmul_rn(cal_code(w, c, lo, q), c), w), err = cal_dot(off, off);
            if (s == 0.f || err < least) {
                s = c;
                least = err;
            }
        }
    }
    return s;
}

// The step's columns b0 .. b0 + CAL_STEP (in the order of the factor) of the rows of W [r, c] (bf16, as released): grid (ceil(r / 8)), 256 threads, a warp a row.
// S [r][c]: d V so far at these columns, given back as the columns' errors d = w - (code times scale). U: u of the step (cal_diag). order [c / 32]: which run of W's each run of the factor is.
// codes [r][c] (a signed byte) and scales [r][c / 32] (bf16), in W's own order; q, lo: the ends of the codes. loss [r] += the row's |d V|^2 over the step. `plain`: each value rounded as it is, no error made up for.
extern "C" __global__ void __launch_bounds__(256) cal_round(const bf16* W, float* S, const float* U, const int* order, int r, int c, int b0, float q, float lo, int plain, signed char* codes, bf16* scales, float* loss) {
    __shared__ float ss[8][CAL_STEP];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 8 + w;
    if (row >= r) return;
    float* sp = S + (size_t)row * c + b0;
    ss[w][lane] = sp[lane];
    ss[w][lane + 32] = sp[lane + 32];
    __syncwarp();
    float v[2], best[2];
    int run[2];
#pragma unroll
    for (int g = 0; g < 2; g++) {
        const int j = lane + 32 * g;
        run[g] = order[b0 / 32 + g];
        v[g] = b2f(W[(size_t)row * c + 32 * run[g] + lane]);
        float m = 0.f;
        for (int i = 0; i <= j; i++) m = fmaf(ss[w][i], U[i * CAL_STEP + j], m);
        best[g] = v[g] + m;
    }
    float sum = 0.f;
#pragma unroll
    for (int g = 0; g < 2; g++) {
        const float s = cal_fit(plain ? v[g] : best[g], q, lo);
        float code = 0.f, val = 0.f, e = 0.f;
        for (int i = 0; i < 32; i++) {
            if (lane == i) {
                code = s == 0.f ? 0.f : cal_code(plain ? v[g] : best[g], s, lo, q);
                val = b2f(f2b(__fmul_rn(code, s)));
                e = (best[g] - val) / U[(i + 32 * g) * (CAL_STEP + 1)];
            }
            const float ei = __shfl_sync(0xffffffffu, e, i);
            sum = fmaf(ei, ei, sum);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int j = lane + 32 * h, at = i + 32 * g;
                if (j > at) best[h] = fmaf(-ei, U[at * CAL_STEP + j], best[h]);
            }
        }
        codes[(size_t)row * c + 32 * run[g] + lane] = (signed char)(int)code;
        if (lane == 0) scales[(size_t)row * (c / 32) + run[g]] = f2b(s);
        sp[lane + 32 * g] = v[g] - val;
    }
    if (lane == 0) loss[row] += sum;
}

// `cal_round` for a matrix that a row layout holds, its transpose packed (glyd-gpu/src/pack.rs `pack_rows`): a scale is of 32 rows of one column, so a warp is 32 rows and each column in turn is fitted
// over them. Grid (ceil(r / 256)), 256 threads; r a multiple of 32. codes [c][r] and scales [c][r / 32] are the pack's own rows, a column of W each; the others as cal_round's.
extern "C" __global__ void __launch_bounds__(256) cal_round_rows(const bf16* W, float* S, const float* U, const int* order, int r, int c, int b0, float q, float lo, int plain, signed char* codes, bf16* scales, float* loss) {
    const int row = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31;
    if (row - lane >= r) return;  // (a warp's: its rows are all in W or none is)
    float* sp = S + (size_t)row * c + b0;
    float v[CAL_STEP], best[CAL_STEP];
    for (int j = 0; j < CAL_STEP; j++) {
        v[j] = b2f(W[(size_t)row * c + 32 * order[b0 / 32 + j / 32] + j % 32]);
        float m = 0.f;
        for (int i = 0; i <= j; i++) m = fmaf(sp[i], U[i * CAL_STEP + j], m);
        best[j] = v[j] + m;
    }
    float sum = 0.f;
    for (int j = 0; j < CAL_STEP; j++) {
        const float x = plain ? v[j] : best[j], s = cal_fit(x, q, lo);
        const float code = s == 0.f ? 0.f : cal_code(x, s, lo, q), val = b2f(f2b(__fmul_rn(code, s))), e = (best[j] - val) / U[j * (CAL_STEP + 1)];
        sum = fmaf(e, e, sum);
        for (int k = j + 1; k < CAL_STEP; k++) best[k] = fmaf(-e, U[j * CAL_STEP + k], best[k]);
        const size_t col = 32 * order[b0 / 32 + j / 32] + j % 32;
        codes[col * r + row] = (signed char)(int)code;
        if (lane == 0) scales[col * (r / 32) + row / 32] = f2b(s);
        sp[j] = v[j] - val;
    }
    loss[row] += sum;
}
