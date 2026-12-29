// The gated residuals' mix (residual.cu `hc_gated`; kind `Residual::GatedStreams`) of four streams on whole Hopper GPUs with its matrices in plain bf16 (src/mix_parts/plain.rs; included after mix_parts.cu, whose activation, weights and
// gates these are, and after dense_hopper.cu and scan_hopper.cu, whose lists of registers and small helpers it takes).
//
// After vLLM's kernels for the same residual (vllm/models/qwen4_exp/nvidia/ops/hc.py; cute_dsl/_hc_down_silu_fma.py, _hc_down_silu_mma.py and hc_up_gate_mix_small_m.py; and _hc_up_gate_mix_sm90_kernel in hc.py; Apache License 2.0,
// Copyright contributors to the vLLM project). Taken from them: that a mix is three launches, the update of the streams with their norm (ours: row_steps.cu), the down product with the inject product as one matrix and the
// activation in the same launch, and the up product with its gates and the mean, the gates never in memory; a block an output for a few rows of the first; tiles of it whose columns are shared out in a cluster of blocks that
// hand each other their sums through their shared memory; blocks of 16 values of all four streams for a few rows of the second, a warp a stream; the weights read before the launch before has ended, and the rows after; and
// blocks of 32 values of all four streams for many rows. Changed here: our roundings (mix_parts.cu); the tile of the first product by wgmma, both sides in shared memory, whatever the rows, with clusters of eight whose
// parts are added in the columns' order; and for many rows of the second one block a processor for the whole launch, which goes through its share of the tiles, with a thread that only feeds, so that the weights of 32 values
// are read once for the rows of a whole share and the sigmoids of one tile are made while the next one multiplies.
//
// The matrices: low [R + 4, 4 D], the down product's R outputs and behind them the inject product's four (without them for a model's last mix, which has none); up [4 D, R]. The values are those the pack's codes stand for, so that
// a mix has other bits than by the packed matrices' kernels only by the order in which its products are added.
//
// A row's sums are the same bits at any number of rows and at any place among them, within each of two kinds of the first launch (few: 1 to 4 rows; tile) and two of the second (few: up to 64; tile).

namespace mp {
constexpr int NS = 4;  // streams

// WG warpgroups of 64 rows each by N outputs a block, the columns shared out over CL blocks; MOST stages of 64 columns in shared memory. There too, once every block of the cluster is through with its stages, the parts of the sums that this block adds: of
// 16 rows (a warp's) by 8 PIECES outputs, a part from each block.
template <int WG_, int N_, int MOST_> struct Low {
    static constexpr int WG = WG_, N = N_, MOST = MOST_, CL = 8, ROWS = 64 * WG, THREADS = 128 * WG + 32, SLOT = (ROWS + N) * 128;
    static constexpr int OWNERS = CL / (4 * WG), PIECES = N / 8 / OWNERS, MEET = CL * PIECES * 32 * 16, HOLDS = MOST * SLOT > MEET ? MOST * SLOT : MEET;
    static constexpr int SHARED = 1024 + HOLDS + 16 * MOST;  // (the way to a multiple of 1024, and two barriers a stage)
    static_assert(OWNERS * PIECES * 8 == N && SLOT % 1024 == 0 && MOST >= 2);
};

// Many rows of the up product: the weights of 32 values of all streams, in pieces of 64 columns, twice (a share's present 32 values and the next); then the stages of the rows' columns, each warpgroup's its own.
struct Gate {
    static constexpr int VALUES = 32, ROWS = 64, RUNG = 4 * 32 * 128, RUNGS = 5, BOTH = RUNGS * RUNG, RING = 4, STAGE = ROWS * 128, THREADS = 288;  // (RUNGS: a rank of up to 320)
    static constexpr int SHARED = 1024 + 2 * BOTH + 2 * RING * STAGE + 16 * (2 + 2 * RING);
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// d [64 rows, N outputs] += a b^T over 16 columns, both in shared memory with their columns along the rows of 128 bytes. A lane has of d, for each piece of eight outputs, rows (lane / 4) and 8 on by outputs 2 (lane % 4) and 1 on.
#define MP_MUL(N, REGS, OUTS, A, B) \
    __device__ __forceinline__ void mul(float (&d)[N / 2], uint64_t a, uint64_t b) { \
        asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" REGS "}, " A ", " B ", 1, 1, 1, 0, 0;\n" : OUTS : "l"(a), "l"(b)); \
    }
#define MP_COMMA ,
#define MP_RA "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23"
#define MP_DA "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
#define MP_RB "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43"
#define MP_DB "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
#define MP_RC "%64, %65, %66, %67"
#define MP_DC "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67])
#define MP_RD "%32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55"
#define MP_DD "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
MP_MUL(48, MP_RA, MP_DA, "%24", "%25")
MP_MUL(88, DH_RA ", " MP_RB, DH_DA MP_COMMA MP_DB, "%44", "%45")
MP_MUL(112, DH_RA ", " MP_RD, DH_DA MP_COMMA MP_DD, "%56", "%57")
MP_MUL(128, DH_RA ", " DH_RB, DH_DA MP_COMMA DH_DB, "%64", "%65")
MP_MUL(136, DH_RA ", " DH_RB ", " MP_RC, DH_DA MP_COMMA DH_DB MP_COMMA MP_DC, "%68", "%69")

// A thread's arrival where `go`; the same instruction for every thread of its warp, which stays together.
__device__ __forceinline__ void arrive_if(uint32_t bar, uint32_t go) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(go) : "memory");
}
// All threads of the cluster's blocks meet; what each wrote to another's shared memory before is there after.
__device__ __forceinline__ void meet() { asm volatile("barrier.cluster.arrive.release;\nbarrier.cluster.wait.acquire;\n" ::: "memory"); }
// Four floats to the place `at` of the shared memory of block `to` of the cluster.
__device__ __forceinline__ void hand(uint32_t at, uint32_t to, const float* v) {
    asm volatile("{\n.reg .b32 there;\nmapa.shared::cluster.u32 there, %0, %1;\nst.shared::cluster.v4.f32 [there], {%2, %3, %4, %5};\n}\n" ::"r"(at), "r"(to), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
}
__device__ __forceinline__ uint32_t two(bf16 a, bf16 b) { return (uint32_t) * reinterpret_cast<const uint16_t*>(&a) | (uint32_t) * reinterpret_cast<const uint16_t*>(&b) << 16; }
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return reinterpret_cast<const uint32_t*>(&v)[i]; }
// 16 bytes from global memory, or zeros. An ordinary read, so that one in front of the wait for the launch before stays there: a read of what "no one writes" may be moved past it.
__device__ __forceinline__ uint4 sixteen(const bf16* p, bool ok) { return ok ? *reinterpret_cast<const uint4*>(p) : make_uint4(0, 0, 0, 0); }

// The down product with its activation and the inject product with its weights, of blocks in clusters: a cluster has a tile of ROWS rows by N outputs, each of its blocks an eighth of the columns.
template <class C> __device__ __forceinline__ void low_tile(const CUtensorMap& xmap, const CUtensorMap& wmap, bf16* mid, float* inj, int K, int R, int M) {
    extern __shared__ __align__(128) uint8_t low_sm[];
    const uint32_t raw = s_addr(low_sm), base = (raw + 1023) & ~1023u, full = base + C::HOLDS, empty = full + 8 * C::MOST;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rank = blockIdx.x % C::CL, tile = blockIdx.x / C::CL;
    const int outs = R + (inj ? NS : 0), across = (outs + C::N - 1) / C::N, n0 = tile % across * C::N, m0 = tile / across * C::ROWS;
    const int S = K / 64, s0 = S * rank / C::CL, n = S * (rank + 1) / C::CL - s0;
    if (tid == 0) {
        for (int i = 0; i < C::MOST; i++) glib::mbar_init(full + 8 * i, 1), glib::mbar_init(empty + 8 * i, C::WG);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    if (warp == 4 * C::WG) {
        // the feeding thread: a stage's rows and weights once both warpgroups are through with what lay there
        if (lane == 0) {
            for (int j = 0; j < n; j++) {
                const int sl = j % C::MOST, k = 64 * (s0 + j);
                const uint32_t to = base + sl * C::SLOT, bar = full + 8 * sl;
                if (j >= C::MOST) glib::mbar_wait(empty + 8 * sl, (j / C::MOST - 1) & 1);
                glib::mbar_expect_tx(bar, C::SLOT);
                glib::tma_2d(to + C::ROWS * 128, &wmap, k, n0, bar);
#pragma unroll
                for (int g = 0; g < C::WG; g++) glib::tma_2d(to + g * 8192, &xmap, k, m0 + 64 * g, bar);
            }
        }
        meet();
        meet();
        return;
    }
    const int wg = tid >> 7;
    float d[C::N / 2];
#pragma unroll
    for (int i = 0; i < C::N / 2; i++) d[i] = 0.f;
    const uint32_t one = (tid & 127) == 0;
    for (int j = 0; j < n; j++) {
        const int sl = j % C::MOST;
        const uint64_t a = glib::sw128_desc(base + sl * C::SLOT + wg * 8192), b = glib::sw128_desc(base + sl * C::SLOT + C::ROWS * 128);
        glib::mbar_wait(full + 8 * sl, (j / C::MOST) & 1);
        sh::keep(d);
        glib::wg_fence();
#pragma unroll
        for (int k = 0; k < 4; k++) mul(d, a + 2 * k, b + 2 * k);
        sh::commit();
        if (j > 0) {  // (two stages' products under way: the one before the last is through)
            glib::wg_wait<1>();
            arrive_if(empty + 8 * ((j - 1) % C::MOST), one);
        }
    }
    glib::wg_wait<0>();
    sh::keep(d);
    meet();  // every block's products are made, so that its stages' memory is free
#pragma unroll
    for (int jn = 0; jn < C::N / 8; jn++) hand(base + ((rank * C::PIECES + jn % C::PIECES) * 32 + lane) * 16, warp * C::OWNERS + jn / C::PIECES, &d[4 * jn]);
    meet();
    const int band = m0 + 16 * (rank / C::OWNERS), first = rank % C::OWNERS * C::PIECES;
    for (int i = warp; i < C::PIECES; i += 4 * C::WG) {
        const float4* const from = reinterpret_cast<const float4*>(low_sm + (base - raw)) + i * 32 + lane;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int c = 0; c < C::CL; c++) {
            const float4 p = from[c * C::PIECES * 32];
            v[0] += p.x, v[1] += p.y, v[2] += p.z, v[3] += p.w;
        }
        const int o = n0 + 8 * (first + i) + 2 * (lane & 3);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int r = band + (lane >> 2) + 8 * h;
            if (r >= M || o >= outs) continue;
            if (o < R) *reinterpret_cast<uint32_t*>(mid + (size_t)r * R + o) = two(mix_silu(v[2 * h], NS), mix_silu(v[2 * h + 1], NS));
            else *reinterpret_cast<float2*>(inj + (size_t)r * NS + (o - R)) = make_float2(mix_weight(v[2 * h], NS), mix_weight(v[2 * h + 1], NS));
        }
    }
}

// The up product of up to 8 G rows with its gates and the mean, a block 16 values: a warp has one stream's weights of them, all R columns in registers, read before the launch before (which writes `mid`) has ended.
template <int G> __device__ __forceinline__ void gate_few(const bf16* __restrict__ up, const bf16* __restrict__ mid, const bf16* __restrict__ xn, bf16* __restrict__ h, int D, int R, int M) {
    constexpr int ROWS = 8 * G, MOST = 10, WIDE = 176;  // (steps of 32 columns of a rank of up to 320; a row's words in shared memory, two rows after each other in banks of their own)
    __shared__ __align__(16) uint32_t low[ROWS][WIDE];
    __shared__ float gated[NS][ROWS][16];
    const int tid = threadIdx.x, stream = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int v0 = 16 * blockIdx.x, m0 = ROWS * blockIdx.y, m = min(M - m0, ROWS), steps = R >> 5, wide = R >> 3;
    uint4 w[MOST][2];
    {
        const bf16* const at = up + (size_t)(stream * D + v0 + g) * R + 8 * t;
#pragma unroll
        for (int k = 0; k < MOST; k++) w[k][0] = sixteen(at + 32 * k, k < steps), w[k][1] = sixteen(at + 32 * k + 8 * (size_t)R, k < steps);
    }
    earlier_done();
    next_may_begin();
    const uint32_t to = s_addr(low);
    for (int i = tid; i < m * wide; i += 128) cp16(to + i / wide * (WIDE * 4) + i % wide * 16, mid + (size_t)(m0 + i / wide) * R + 8 * (i % wide), true);
    cp_commit();
    float x[G][4], acc[G][4];
#pragma unroll
    for (int i = 0; i < G; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const int r = 8 * i + 2 * t + (q & 1);
            x[i][q] = r < m ? b2f(xn[((size_t)(m0 + r) * NS + stream) * D + v0 + g + 8 * (q >> 1)]) : 0.f;
            acc[i][q] = 0.f;
        }
    cp_wait<0>();
    __syncthreads();
#pragma unroll
    for (int k = 0; k < MOST; k++) {
        if (k >= steps) continue;
        // (a lane's 16 bytes are eight columns in a row and not the four pairs the tile takes from it: which column is which makes no difference to a sum, so long as both sides have the same one)
        uint4 b[G];
#pragma unroll
        for (int i = 0; i < G; i++) b[i] = *reinterpret_cast<const uint4*>(&low[8 * i + g][16 * k + 4 * t]);
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t a[4] = {word(w[k][0], 2 * e), word(w[k][1], 2 * e), word(w[k][0], 2 * e + 1), word(w[k][1], 2 * e + 1)};
#pragma unroll
            for (int i = 0; i < G; i++) mma16816(acc[i], a, word(b[i], 2 * e), word(b[i], 2 * e + 1));  // (rows past the last: words nobody wrote, columns of sums nobody reads)
        }
    }
#pragma unroll
    for (int i = 0; i < G; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) gated[stream][8 * i + 2 * t + (q & 1)][g + 8 * (q >> 1)] = mix_r(mix_r(mix_gate(mix_r(acc[i][q]))) * x[i][q]);
    __syncthreads();
#pragma unroll
    for (int k = 0; k < G; k++) {
        const int i = tid + 128 * k, r = i >> 4, v = i & 15;
        if (r >= m) continue;
        float sum = 0.f;
#pragma unroll
        for (int s = 0; s < NS; s++) sum += gated[s][r][v];
        h[(size_t)(m0 + r) * D + v0 + v] = f2b(sum * (1.f / NS));
    }
}

// The same of many rows. The tiles are 64 rows by 32 values of all streams, the rows' tiles of a value one after another, and a block has a run of them: its two warpgroups take them by turns, and a run that goes on past the
// last rows of its 32 values goes on with the next 32's weights, read while the present ones are in use.
__device__ __forceinline__ void gate_tile(const CUtensorMap& mmap, const CUtensorMap& wmap, const bf16* xn, bf16* out, int D, int R, int M) {
    using C = Gate;
    extern __shared__ __align__(128) uint8_t gate_sm[];
    const uint32_t raw = s_addr(gate_sm), base = (raw + 1023) & ~1023u, ring = base + 2 * C::BOTH, came = ring + 2 * C::RING * C::STAGE, left = came + 16, full = left + 16, empty = full + 16 * C::RING;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, S = R / 64, T = (M + C::ROWS - 1) / C::ROWS;
    const int64_t all = (int64_t)T * (D / C::VALUES), nb = gridDim.x;
    const int u0 = (int)(blockIdx.x * all / nb), u1 = (int)((blockIdx.x + 1) * all / nb), v0 = u0 / T, runs = (u1 - 1) / T - v0 + 1;  // (from the 32 values v0 on, so many times 32)
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < 2; i++) glib::mbar_init(came + 8 * i, 1), glib::mbar_init(left + 8 * i, 2);
#pragma unroll
        for (int i = 0; i < 2 * C::RING; i++) glib::mbar_init(full + 8 * i, 1), glib::mbar_init(empty + 8 * i, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const auto from = [&](int l) { return max(u0, (v0 + l) * T); };
    const auto upto = [&](int l) { return min(u1, (v0 + l + 1) * T); };
    if (warp == 8) {
        if (lane != 0) return;
        const auto weights = [&](int l) {
            const uint32_t bar = came + 8 * (l & 1);
            if (l >= 2) glib::mbar_wait(left + 8 * (l & 1), ((l >> 1) - 1) & 1);
            glib::mbar_expect_tx(bar, S * C::RUNG);
            for (int c = 0; c < S; c++)
#pragma unroll
                for (int s = 0; s < NS; s++) glib::tma_2d(base + (l & 1) * C::BOTH + c * C::RUNG + s * 4096, &wmap, 64 * c, s * D + C::VALUES * (v0 + l), bar);
        };
        weights(0);
        if (runs > 1) weights(1);
        int fed[2] = {0, 0};
        for (int l = 0; l < runs; l++) {
            for (int u = from(l); u < upto(l); u++) {
                const int wg = (u - u0) & 1;
                for (int s = 0; s < S; s++) {
                    const int j = fed[wg]++, sl = wg * C::RING + j % C::RING;
                    if (j >= C::RING) glib::mbar_wait(empty + 8 * sl, (j / C::RING - 1) & 1);
                    glib::mbar_expect_tx(full + 8 * sl, C::STAGE);
                    glib::tma_2d(ring + sl * C::STAGE, &mmap, 64 * s, C::ROWS * (u - (v0 + l) * T), full + 8 * sl);
                }
            }
            if (l >= 1 && l + 1 < runs) weights(l + 1);
        }
        return;
    }
    const int wg = tid >> 7, w = warp & 3, g = lane >> 2, q = lane & 3;
    const uint32_t one = (tid & 127) == 0;
    int j = 0;  // (this warpgroup's stages so far)
    for (int l = 0; l < runs; l++) {
        const int v = C::VALUES * (v0 + l);
        glib::mbar_wait(came + 8 * (l & 1), (l >> 1) & 1);
        for (int u = from(l); u < upto(l); u++) {
            if (((u - u0) & 1) != wg) continue;
            const int m0 = C::ROWS * (u - (v0 + l) * T) + 16 * w + g;  // (this lane's first row of two, 8 apart)
            float d[64];
#pragma unroll
            for (int i = 0; i < 64; i++) d[i] = 0.f;
            for (int s = 0; s < S; s++, j++) {
                const int sl = wg * C::RING + j % C::RING;
                const uint64_t a = glib::sw128_desc(ring + sl * C::STAGE), b = glib::sw128_desc(base + (l & 1) * C::BOTH + s * C::RUNG);
                glib::mbar_wait(full + 8 * sl, (j / C::RING) & 1);
                sh::keep(d);
                glib::wg_fence();
#pragma unroll
                for (int k = 0; k < 4; k++) mul(d, a + 2 * k, b + 2 * k);
                sh::commit();
                if (s > 0) {
                    glib::wg_wait<1>();
                    arrive_if(empty + 8 * (wg * C::RING + (j - 1) % C::RING), one);
                }
            }
            // the streams' values, 16 bytes a lane, on their way beside the last products
            uint4 x[2][NS];
#pragma unroll
            for (int h = 0; h < 2; h++)
#pragma unroll
                for (int s = 0; s < NS; s++) x[h][s] = sixteen(xn + ((size_t)(m0 + 8 * h) * NS + s) * D + v + 8 * q, m0 + 8 * h < M);
            glib::wg_wait<0>();
            sh::keep(d);
            arrive_if(empty + 8 * (wg * C::RING + (j - 1) % C::RING), one);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                float2 sum[4];
#pragma unroll
                for (int i = 0; i < 4; i++) sum[i] = make_float2(0.f, 0.f);
#pragma unroll
                for (int s = 0; s < NS; s++) {
                    uint32_t xs[4];
                    mix_turn(xs, x[h][s], q);  // (now this lane's pairs of values: its columns of each of the four pieces of eight)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float* const at = &d[4 * (4 * s + i) + 2 * h];
                        const float2 e = bf2(mix_pack(at[0], at[1])), p = bf2(sk_fma2(mix_pack(mix_gate(e.x), mix_gate(e.y)), xs[i], 0x80008000u));
                        sum[i].x += p.x, sum[i].y += p.y;
                    }
                }
                constexpr float mean = 1.f / NS;
                uint32_t to[4];
                mix_turn(to, make_uint4(mix_pack(sum[0].x * mean, sum[0].y * mean), mix_pack(sum[1].x * mean, sum[1].y * mean), mix_pack(sum[2].x * mean, sum[2].y * mean), mix_pack(sum[3].x * mean, sum[3].y * mean)), q);
                if (m0 + 8 * h < M) *reinterpret_cast<uint4*>(out + (size_t)(m0 + 8 * h) * D + v + 8 * q) = make_uint4(to[0], to[1], to[2], to[3]);
            }
        }
        arrive_if(left + 8 * (l & 1), one);
    }
}
#endif
}  // namespace mp

// The first launch for 1 to 4 rows x [M, K]: a block an output, whose row of the matrix it reads before the launch before (which writes x) has ended.
extern "C" __global__ void __launch_bounds__(128, 3) mix_low_few(const bf16* low, const bf16* x, bf16* mid, float* inj, int K, int R, int M) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    constexpr int MOST = 10;  // (a thread's 16-byte words of a row: rows of up to 10,240 values)
    const int o = blockIdx.x, at = 8 * threadIdx.x;
    uint4 w[MOST];
#pragma unroll
    for (int i = 0; i < MOST; i++) w[i] = mp::sixteen(low + (size_t)o * K + at + 1024 * i, at + 1024 * i < K);
    earlier_done();
    next_may_begin();
    for (int m = 0; m < M; m += 2) {
        uint4 v[2][MOST];
#pragma unroll
        for (int u = 0; u < 2; u++)
#pragma unroll
            for (int i = 0; i < MOST; i++) v[u][i] = mp::sixteen(x + (size_t)(m + u) * K + at + 1024 * i, m + u < M && at + 1024 * i < K);
#pragma unroll
        for (int u = 0; u < 2; u++) {
            if (m + u >= M) continue;
            float sum = 0.f;
#pragma unroll
            for (int i = 0; i < 4 * MOST; i++) {
                const float2 a = bf2(mp::word(w[i >> 2], i & 3)), b = bf2(mp::word(v[u][i >> 2], i & 3));
                sum = fmaf(a.y, b.y, fmaf(a.x, b.x, sum));
            }
            sum = block_sum(sum);
            if (threadIdx.x != 0) continue;
            if (o < R) mid[(size_t)(m + u) * R + o] = mix_silu(sum, mp::NS);
            else inj[(size_t)(m + u) * mp::NS + (o - R)] = mix_weight(sum, mp::NS);
        }
    }
#else
    __trap();
#endif
}

// The first launch for more rows, by the block's warpgroups and outputs (src/mix_parts/plain.rs `FORMS`).
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MIX_LOW_BODY(WG, N, MOST) mp::low_tile<mp::Low<WG, N, MOST>>(xmap, wmap, mid, inj, K, R, M)
#else
#define MIX_LOW_BODY(WG, N, MOST) __trap()
#endif
#define MIX_LOW(NAME, WG, N, MOST, THREADS_A_BLOCK, SHARED_BYTES) \
    extern "C" __global__ void __launch_bounds__(THREADS_A_BLOCK, 2) mix_low_##NAME(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap wmap, bf16* mid, float* inj, int K, int R, int M) { waits_first(); \
        static_assert(mp::Low<WG, N, MOST>::SHARED == SHARED_BYTES && mp::Low<WG, N, MOST>::THREADS == THREADS_A_BLOCK, "src/mix_parts/plain.rs `FORMS`"); \
        MIX_LOW_BODY(WG, N, MOST); \
    }
MIX_LOW(64x48, 1, 48, 6, 160, 87136)
MIX_LOW(128x48, 2, 48, 4, 288, 91200)
MIX_LOW(128x88, 2, 88, 4, 288, 111680)
MIX_LOW(128x112, 2, 112, 3, 288, 93232)
MIX_LOW(128x136, 2, 136, 3, 288, 102448)

// The second launch for up to 64 rows, by the tiles of 8 rows a block has.
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define MIX_GATE_BODY(G) mp::gate_few<G>(up, mid, xn, h, D, R, M)
#else
#define MIX_GATE_BODY(G) __trap()
#endif
#define MIX_GATE(G) \
    extern "C" __global__ void __launch_bounds__(128, 2) mix_gate_few##G(const bf16* up, const bf16* mid, const bf16* xn, bf16* h, int D, int R, int M) { MIX_GATE_BODY(G); }
MIX_GATE(1)
MIX_GATE(2)
MIX_GATE(3)
MIX_GATE(4)

// The second launch for more rows: a block a processor.
extern "C" __global__ void __launch_bounds__(288, 1) mix_gate_tile(const __grid_constant__ CUtensorMap mmap, const __grid_constant__ CUtensorMap wmap, const bf16* xn, bf16* h, int D, int R, int M) {
    waits_first();
    static_assert(mp::Gate::SHARED == 230560 && mp::Gate::THREADS == 288, "src/mix_parts/plain.rs `GATE_SHARED`");
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    mp::gate_tile(mmap, wmap, xn, h, D, R, M);
#else
    __trap();
#endif
}
