// Hummingbird for dense models (included by engine.cu after moe_hbg.cu, whose helpers it uses; src/hb_dense.rs, src/hbd_mat.rs, #636): a dense matrix of `rows` codebook rows of any width W in
// runs of 32 (moe_hb.cu's three arrays: `codes`, 2 or 3 bits a weight, a row W * bits / 8 bytes; `scales`, a bf16 a run of 32, [row][run]; `cb`, the row's codebook of 2^bits bf16), each row R w_n in the
// basis of the matrix's own rotation R = (I x H_b) diag(signs): hbg_rot_in turns a token's input once (x' = R x, fp32), and y_n = <R w_n, x'> = <w_n, x> is in the model's basis, nothing rotated back.
//
// hbd_lin2, hbd_lin3 (grid (tokens, ceil(rows / 64)), 256 threads: 8 warps of 8 rows each): y [token][n] (bf16, rows `ys` elements apart) = the sum over row n's runs of scale * (the run's 32 entries times
// x' in order from 0, fmaf), the runs of a lane in order (lane l has the runs l, l + 32, .. of each piece), the 32 lanes' sums by an xor-shuffle tree, one rounding to bf16 (`wide`: none, y of floats). A token's x' is staged in
// shared memory a piece of 8,192 values at a time (a run in 36 floats, hbg_up's layout), so a row may be as wide as the matrix's input (an MLP's intermediate width). No atomics: a row's sum depends
// on the row and the token alone (the same bits at any number of tokens).
// hbd_unpack2, hbd_unpack3 (grid (n, ceil(R / 8)), 256 threads: a warp a run): w16 [j][c] (bf16) = bf16(scale * entry) of rows r0 + j, j < n: the rows in the rotated basis decoded for a dense
// product of many tokens.
// hbd_rot16 (hbg_rot_in's grid): xr16 [token][W] = bf16(R x), hbg_rot_in's butterflies, for that product.
// hbd_put (grid (tokens, ceil(n / 256)), 256 threads): y [token][j] = tmp [token][j] for j < n, y's rows `ys` apart: a slice of a product's rows into its output.
// hbd_colsq (grid (ceil(W / 256)), 256 threads): out [c] = the sum over the m rows of x [r][c]^2 (fp32, rows in order): the corpus pass's sums of a product's input.

#define HBD_ROWS 64     // rows a block of hbd_lin takes (8 warps of 8)
#define HBD_PIECE 256   // runs of 32 of x' a block stages at a time: 8,192 values

template <int BITS>
__device__ __forceinline__ void hbd_lin_t(const float* xr, const unsigned char* codes, const unsigned char* scales, const unsigned char* cb, bf16* y, int rows, int W, int ys, int wide) {
    constexpr int NCB = 1 << BITS;
    __shared__ __align__(16) float xs[HBD_PIECE * HBG_XPAD];
    __shared__ float tab[8][NCB];
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int R = W >> 5;
    const size_t cstride = (size_t)R * 4 * BITS;  // bytes of a row's codes
    const unsigned short* book = reinterpret_cast<const unsigned short*>(cb);
    const int n0 = blockIdx.y * HBD_ROWS + warp * 8;
    const float* xp = xr + (size_t)t * W;
    float acc[8];
#pragma unroll
    for (int u = 0; u < 8; u++) acc[u] = 0.f;
    for (int p0 = 0; p0 < R; p0 += HBD_PIECE) {
        const int pr = min(HBD_PIECE, R - p0);  // runs of this piece
        __syncthreads();  // (the last piece is read)
        for (int q = tid; q < pr * 8; q += 256) *reinterpret_cast<float4*>(xs + (q >> 3) * HBG_XPAD + 4 * (q & 7)) = *reinterpret_cast<const float4*>(xp + (size_t)p0 * 32 + 4 * q);
        __syncthreads();
#pragma unroll
        for (int u = 0; u < 8; u++) {
            const int n = n0 + u;
            if (n < rows) {  // (the warp's: n is the same for its lanes)
                if (lane < NCB) tab[warp][lane] = hb_bf(book[(size_t)n * NCB + lane]);
                __syncwarp();
                float a = acc[u];
                for (int r = lane; r < pr; r += 32) {
                    const size_t g = (size_t)p0 + r;  // the run in the row
                    const unsigned* cp = reinterpret_cast<const unsigned*>(codes + (size_t)n * cstride + 4 * BITS * g);
                    unsigned cw[BITS];
#pragma unroll
                    for (int w = 0; w < BITS; w++) cw[w] = cp[w];
                    const float sc = hb_bf(*reinterpret_cast<const unsigned short*>(scales + ((size_t)n * R + g) * 2));
                    const float* xv = xs + r * HBG_XPAD;
                    float s = 0.f;
#pragma unroll
                    for (int q = 0; q < 32; q += 4) {
                        const float4 x4 = *reinterpret_cast<const float4*>(xv + q);
                        s = fmaf(tab[warp][hb_code<BITS>(cw, q)], x4.x, s);
                        s = fmaf(tab[warp][hb_code<BITS>(cw, q + 1)], x4.y, s);
                        s = fmaf(tab[warp][hb_code<BITS>(cw, q + 2)], x4.z, s);
                        s = fmaf(tab[warp][hb_code<BITS>(cw, q + 3)], x4.w, s);
                    }
                    a = fmaf(sc, s, a);
                }
                acc[u] = a;
                __syncwarp();  // (the table is read: the next row's may be written)
            }
        }
    }
#pragma unroll
    for (int u = 0; u < 8; u++) {
        float a = acc[u];
        for (int off = 1; off < 32; off <<= 1) a += __shfl_xor_sync(MOE_FULL, a, off);
        if (lane == 0 && n0 + u < rows) small_put(y, (size_t)t * ys + n0 + u, a, wide);
    }
}

extern "C" __global__ void __launch_bounds__(256) hbd_lin2(const float* xr, const unsigned char* codes, const unsigned char* scales, const unsigned char* cb, bf16* y, int rows, int W, int ys, int wide) {
    hbd_lin_t<2>(xr, codes, scales, cb, y, rows, W, ys, wide);
}
extern "C" __global__ void __launch_bounds__(256) hbd_lin3(const float* xr, const unsigned char* codes, const unsigned char* scales, const unsigned char* cb, bf16* y, int rows, int W, int ys, int wide) {
    hbd_lin_t<3>(xr, codes, scales, cb, y, rows, W, ys, wide);
}

template <int BITS>
__device__ __forceinline__ void hbd_unpack_t(const unsigned char* codes, const unsigned char* scales, const unsigned char* cb, bf16* w16, int r0, int W) {
    constexpr int NCB = 1 << BITS;
    const int R = W >> 5;
    const int run = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (run >= R) return;
    const size_t n = (size_t)r0 + blockIdx.x;
    const unsigned* cp = reinterpret_cast<const unsigned*>(codes + n * R * 4 * BITS + 4 * BITS * (size_t)run);
    unsigned cw[BITS];
#pragma unroll
    for (int w = 0; w < BITS; w++) cw[w] = cp[w];
    const float sc = hb_bf(*reinterpret_cast<const unsigned short*>(scales + (n * R + run) * 2));
    const unsigned short* book = reinterpret_cast<const unsigned short*>(cb);
    w16[(size_t)blockIdx.x * W + (size_t)run * 32 + lane] = f2b(sc * hb_bf(book[n * NCB + hb_code<BITS>(cw, lane)]));
}

extern "C" __global__ void __launch_bounds__(256) hbd_unpack2(const unsigned char* codes, const unsigned char* scales, const unsigned char* cb, bf16* w16, int r0, int W) {
    hbd_unpack_t<2>(codes, scales, cb, w16, r0, W);
}
extern "C" __global__ void __launch_bounds__(256) hbd_unpack3(const unsigned char* codes, const unsigned char* scales, const unsigned char* cb, bf16* w16, int r0, int W) {
    hbd_unpack_t<3>(codes, scales, cb, w16, r0, W);
}

// xr16 [T, W] (bf16) = bf16(scale H (signs o x)) on each run of b values: hbg_rot_in's grid and arithmetic, its output rounded once.
extern "C" __global__ void __launch_bounds__(256) hbd_rot16(const bf16* x, int xs, const signed char* signs, bf16* xr16, int W, int b, float scale) {
    __shared__ float sm[1024];
    const size_t t = blockIdx.x;
    const int c = blockIdx.y * 4 * blockDim.x + 4 * threadIdx.x;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    if (c < W) {
#pragma unroll
        for (int q = 0; q < 4; q++) v[q] = (float)signs[c + q] * b2f(x[t * xs + c + q]);
    }
    hbg_wht(v, sm, b);
    if (c < W) {
#pragma unroll
        for (int q = 0; q < 4; q++) xr16[t * W + c + q] = f2b(scale * v[q]);
    }
}

extern "C" __global__ void __launch_bounds__(256) hbd_put(const bf16* tmp, int n, bf16* y, int ys) {
    const int j = blockIdx.y * 256 + threadIdx.x;
    if (j < n) y[(size_t)blockIdx.x * ys + j] = tmp[(size_t)blockIdx.x * n + j];
}

extern "C" __global__ void __launch_bounds__(256) hbd_colsq(const bf16* x, int m, int W, float* out) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= W) return;
    float s = 0.f;
    for (int r = 0; r < m; r++) {
        const float v = b2f(x[(size_t)r * W + c]);
        s = fmaf(v, v, s);
    }
    out[c] = s;
}
