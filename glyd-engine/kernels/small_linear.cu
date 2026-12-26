// The products of the small bf16 matrices that the library does not pack, every family's: a row of x a block, and for a pass of many rows eight (src/kern/small_linear.rs picks).

// The sum of one output of a small bf16 product by the 32 lanes of a warp: a row xr of x times the row wr of W, K values; `wide`: by 16-byte loads (K and both rows allow them).
__device__ __forceinline__ float small_row(const bf16* xr, const bf16* wr, int K, bool wide) {
    const int lane = threadIdx.x & 31;
    float s = 0.f;
    if (wide) {
        const uint4* xv = reinterpret_cast<const uint4*>(xr);
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        for (int k = lane; k < (K >> 3); k += 32) {
            const uint4 a = xv[k], b = wv[k];
            const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 fa = __bfloat1622float2(a2[j]), fb = __bfloat1622float2(b2[j]);
                s = fmaf(fa.x, fb.x, s);
                s = fmaf(fa.y, fb.y, s);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) s = fmaf(b2f(xr[k]), b2f(wr[k]), s);
    }
    return warp_sum(s);
}
__device__ __forceinline__ bool small_wide(const bf16* xr, const bf16* W, int K) { return (K & 7) == 0 && ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(W)) & 15) == 0; }

// Output i of such a product: its sum rounded to bf16, or, where `floats`, as it is, y then floats (a head's logits).
__device__ __forceinline__ void small_put(bf16* y, size_t i, float s, int floats) {
    if (floats) reinterpret_cast<float*>(y)[i] = s;
    else y[i] = f2b(s);
}

// y [m, N] = x [m, K] W^T for a small bf16 W [N, K] (a matrix the library cannot pack: its rows not a multiple of 64): fp32 sums, one rounding (none where `floats`). Block a row of x, a warp an output.
// Row blockIdx.x of x times W's rows: a warp a row of W, the rows spread over gridDim.y blocks (a decode step's one row of x would
// otherwise leave the product to one block); 16-byte loads where K and the rows allow them.
extern "C" __global__ void small_linear(const bf16* x, int xs, const bf16* W, bf16* y, int ys, int N, int K, int floats) {
    waits_first();
    const bf16* xr = x + (size_t)blockIdx.x * xs;
    const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const bool wide = small_wide(xr, W, K);
    for (int o = blockIdx.y * nw + w; o < N; o += nw * gridDim.y) {
        const float s = small_row(xr, W + (size_t)o * K, K, wide);
        if ((threadIdx.x & 31) == 0) small_put(y, (size_t)blockIdx.x * ys + o, s, floats);
    }
}

// small_linear for a pass of many rows, the same bits. A block takes 8 rows of x and 32 of W, a warp 4 of W's, so W is read from L2 once for 8 rows of x where small_linear reads it once for each. Every sum is
// small_linear's: lane l adds the products of the 16-byte words l, l + 32, ... in their order, then warp_sum and one rounding. Grid [ceil(M / 8), ceil(N / 32)], 256 threads. K and xs multiples of 8, x and W on
// 16 bytes. A place of the last block past M or N repeats the last row and is not written.
extern "C" __global__ void __launch_bounds__(256) small_linear_rows(const bf16* x, int xs, const bf16* W, bf16* y, int ys, int M, int N, int K, int floats) {
    waits_first();
    constexpr int TR = 8, TO = 4;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * TR, o0 = (blockIdx.y * 8 + w) * TO;
    if (o0 >= N) return;
    const uint4 *xv[TR], *wv[TO];
#pragma unroll
    for (int r = 0; r < TR; r++) xv[r] = reinterpret_cast<const uint4*>(x + (size_t)min(r0 + r, M - 1) * xs);
#pragma unroll
    for (int o = 0; o < TO; o++) wv[o] = reinterpret_cast<const uint4*>(W + (size_t)min(o0 + o, N - 1) * K);
    float s[TO][TR];
#pragma unroll
    for (int o = 0; o < TO; o++)
#pragma unroll
        for (int r = 0; r < TR; r++) s[o][r] = 0.f;
    for (int k = lane; k < (K >> 3); k += 32) {
        float2 b[TO][4];
#pragma unroll
        for (int o = 0; o < TO; o++) {
            const uint4 v = wv[o][k];
            const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int j = 0; j < 4; j++) b[o][j] = __bfloat1622float2(v2[j]);
        }
#pragma unroll
        for (int r = 0; r < TR; r++) {
            const uint4 u = xv[r][k];
            const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 a = __bfloat1622float2(u2[j]);
#pragma unroll
                for (int o = 0; o < TO; o++) {
                    s[o][r] = fmaf(a.x, b[o][j].x, s[o][r]);
                    s[o][r] = fmaf(a.y, b[o][j].y, s[o][r]);
                }
            }
        }
    }
#pragma unroll
    for (int o = 0; o < TO; o++)
#pragma unroll
        for (int r = 0; r < TR; r++) {
            const float t = warp_sum(s[o][r]);
            if (lane == 0 && o0 + o < N && r0 + r < M) small_put(y, (size_t)(r0 + r) * ys + o0 + o, t, floats);
        }
}
