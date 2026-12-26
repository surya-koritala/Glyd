// The gated residuals' mix of a pass of more rows than a block of mix_parts.cu takes on one read of its weights (src/mix_parts/many.rs picks; included after mix_parts.cu, whose up product, gates and mean these are).
//
// mix_up_inject*: the up product with the gates and the mean as mix_up*, and beside them the inject product [M, ns D] W^T of the same normed streams with the weights it makes. hc_gated (residual.cu) reads each row's streams
// twice, for the mean and for the inject product, and its gates [M, ns D] from memory, where the up product wrote them. A block here has 32 values of every stream of its rows at hand for the mean: with the same
// words it makes the terms of those values in the inject product, and the last block of a tile of rows to end adds the blocks' parts in the blocks' order.
//
// The parts are cut by the width of a stream alone and a row's own are added in one order wherever it lies in its tile: a row's weights are the same bits at any number of rows and at any place among them.

// The 16 lanes' shares of a sum, for 16 sums at once: in each round a lane hands half of the sums it holds to the lane that goes on with them and takes the other half's shares from it, and ends with the sum of its own number.
// (15 words sent for 16 sums; the same pairs of lanes meet for each of the sums, so that they are all added in one order.)
__device__ __forceinline__ float mix_meet(float (&p)[16], int lane) {
#pragma unroll
    for (int b = 8; b; b >>= 1) {
        const bool up = lane & b;
#pragma unroll
        for (int i = 0; i < b; i++) {
            const float keep = up ? p[i + b] : p[i], give = up ? p[i] : p[i + b];
            p[i] = keep + __shfl_xor_sync(0xffffffffu, give, b);
        }
    }
    return p[0];
}

// Block (32 values, tile of MIX_ROWS rows). h [M, D] as mix_up_tiles writes it; inj [M, ns] (fp32) by W [ns, ns D] (bf16). parts: [tiles][D / 32][MIX_ROWS][4] fp32; done: a count for each tile, 0 before and after a launch.
template <int BITS, bool X>
__device__ __forceinline__ void mix_up_inject(const unsigned char* __restrict__ data, const unsigned char* __restrict__ blocks, const bf16* __restrict__ W, const bf16* __restrict__ mid, const bf16* __restrict__ xn, bf16* h, float* inj,
                                              float* parts, int* done, int D, int R, int ns, int M, uint32_t base) {
    constexpr int SUMS = MIX_ROWS * 4;  // (a tile's: one for each thread of a block)
    __shared__ __align__(16) MixShared sh;
    __shared__ int left;
    const int tile = blockIdx.y, m0 = tile * MIX_ROWS, m = min(M - m0, MIX_ROWS), C = gridDim.x, c = blockIdx.x, d0 = 32 * c;
    const int pair = threadIdx.x & 15, row = threadIdx.x >> 4;  // (a thread's pair of values, and the first of its rows, 16 apart)
    // (W's words on their way while the product is made)
    uint32_t wv[4][4];
#pragma unroll
    for (int o = 0; o < 4; o++)
#pragma unroll
        for (int s = 0; s < 4; s++) wv[o][s] = o < ns && s < ns ? __ldg(reinterpret_cast<const uint32_t*>(W + (size_t)(o * ns + s) * D + d0 + 2 * pair)) : 0u;
    mix_up_tiles<BITS, X, MIX_ROWS / 8>(sh, data, blocks, mid, xn, h, D, R, ns, M, base, m0, m);
    float p[16];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const int r = row + 16 * k;
        float2 x[4];
#pragma unroll
        for (int s = 0; s < 4; s++) x[s] = bf2(r < m && s < ns ? __ldg(reinterpret_cast<const uint32_t*>(xn + ((size_t)(m0 + r) * ns + s) * D + d0 + 2 * pair)) : 0u);
#pragma unroll
        for (int o = 0; o < 4; o++) {
            float a = 0.f;
#pragma unroll
            for (int s = 0; s < 4; s++) {
                const float2 w = bf2(wv[o][s]);
                a = fmaf(w.y, x[s].y, fmaf(w.x, x[s].x, a));
            }
            p[4 * k + o] = a;
        }
    }
    const float mine = mix_meet(p, pair);
    {
        const int r = row + 16 * (pair >> 2), o = pair & 3;
        if (r < m && o < ns) parts[((size_t)tile * C + c) * SUMS + 4 * r + o] = mine;
    }
    // counted in after its sums are out: the last block of the tile adds all the blocks'
    __syncthreads();
    __threadfence();
    if (threadIdx.x == 0) {
        int* n = done + tile;
        left = C - 1 - atomicAdd(n, 1);
        if (left == 0) *n = 0;
    }
    __syncthreads();
    if (left != 0) return;
    __threadfence();
    const int r = threadIdx.x >> 2, o = threadIdx.x & 3;
    if (r >= m || o >= ns) return;
    const float* all = parts + (size_t)tile * C * SUMS + threadIdx.x;
    float sum = 0.f;
    for (int b = 0; b < C; b += 32) {
        float v[32];
#pragma unroll
        for (int k = 0; k < 32; k++) v[k] = b + k < C ? __ldcg(all + (size_t)(b + k) * SUMS) : 0.f;
#pragma unroll
        for (int k = 0; k < 32; k++) sum += v[k];
    }
    inj[(size_t)(m0 + r) * ns + o] = mix_weight(sum, ns);
}

#define MIX_MANY(L, BITS, X) \
    extern "C" __global__ void __launch_bounds__(256, 1) mix_up_inject##L(const unsigned char* data, const unsigned char* blocks, const bf16* w, const bf16* mid, const bf16* xn, bf16* h, float* inj, float* parts, int* done, int D, int R, int ns, int M, unsigned base) { waits_first(); mix_up_inject<BITS, X>(data, blocks, w, mid, xn, h, inj, parts, done, D, R, ns, M, base); }
MIX_MANY(l4, 4, false)
MIX_MANY(l5, 5, false)
MIX_MANY(l6, 6, false)
MIX_MANY(l4h, 4, true)
