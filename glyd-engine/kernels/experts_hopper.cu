// The experts' two products for a pass of many rows on Hopper (sm_90a), by wgmma. Included by engine.cu after fold.cu, whose library it takes its instructions from; src/experts_hopper.rs launches it.
//
// The form is that of humming-kernels' grouped product (Apache License 2.0, https://github.com/vllm-project/humming: include/humming/kernel/humming_ws.cuh, and what its tuner picks for experts on
// this GPU, src/humming/tune/sm90.py). Taken from it: one block a processor for the whole launch, which goes from unit to unit without its ring of stages running empty; warps that only fetch, beside
// warpgroups that decode a stage's codes from shared memory straight into the registers wgmma reads the weights from; the pairs sorted by expert, tiles of 64 pairs of one expert filled up with nothing.
// Ours, and different from it: the weights as our packs hold them (the first product's in the block layout, the second's in the row layout, at four, five and six bits), K never cut into parts,
// so that the bits of a pair's sums are the same whatever pairs share the pass, and the first product's rows left in the plan's order, which the second one reads.
//
// A unit is a tile (up to 64 pairs of one expert) by a group of outputs: 384 of the first product's, 256 of the second's. Unit u is the block's u mod the number of blocks: nothing is taken by timing.
// A stage of the ring is 64 columns of K: the pairs' values as wgmma wants them (128 bytes a pair, rows of eight swizzled) and the weights' bytes as the pack holds them. The fetching warps wait until every
// consumer has let a stage go, fill it and say so; both sides through an mbarrier a stage. The consumers' sums are not the step products' bits: wgmma adds a pair's terms in an order of its own.
//
// The registers are shared out with setmaxnreg: a block's threads begin with 65,536 / threads each, the fetching warps give most of theirs back and the consumers take them. The shares must add up to what the
// block began with, or the consumers wait for ever: `Regs` counts them.

namespace hx {
constexpr int FETCH = 4, TILE = 64;  // fetching warps, pairs a tile
template <int WG> struct Regs {
    static constexpr int THREADS = 128 * WG + 32 * FETCH, EACH = 65536 / THREADS / 8 * 8 < 248 ? 65536 / THREADS / 8 * 8 : 248, FETCHES = 48;
    static constexpr int ROOM = (THREADS * EACH - 32 * FETCH * FETCHES) / (128 * WG) / 8 * 8, USES = ROOM < 248 ? ROOM : 248;
    static_assert(32 * FETCH * FETCHES + 128 * WG * USES <= THREADS * EACH, "the consumers would wait for registers for ever");
};

#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
// Two weights: their codes' low four bits at bits 0 and 16 of `lo`, the bits above those at 0 and 16 of `hi`, times the scale both halves of `scale` hold, as the step products decode them.
template <int BITS> __device__ __forceinline__ uint32_t weights(uint32_t lo, uint32_t hi, uint32_t scale) {
    constexpr uint32_t OFF = 0x43004300u | ((1u << (BITS - 1)) * 0x00010001u);
    uint32_t x = 0x43004300u | (lo & 0x000F000Fu);
    if (BITS == 5) x |= (hi & 0x00010001u) << 4;
    if (BITS == 6) x |= (hi & 0x00030003u) << 4;
    const uint32_t off = OFF;
    const __nv_bfloat162 v = __hmul2(__hsub2(*reinterpret_cast<const __nv_bfloat162*>(&x), *reinterpret_cast<const __nv_bfloat162*>(&off)), *reinterpret_cast<const __nv_bfloat162*>(&scale));
    return *reinterpret_cast<const uint32_t*>(&v);
}
__device__ __forceinline__ void cp8(uint32_t dst, const void* src, int bytes) { asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(bytes)); }
// The ring: a barrier a stage that its fetches count down, and one that its consumers' warps do.
struct Ring {
    uint32_t base, full, empty;
    int slot, stages;
    __device__ __forceinline__ uint32_t at(int j) const { return base + j % stages * slot; }
    __device__ __forceinline__ void init(int fetchers, int warps) const {
        for (int i = 0; i < stages; i++) glib::mbar_init(full + 8 * i, fetchers), glib::mbar_init(empty + 8 * i, warps);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __device__ __forceinline__ void wait_empty(int j) const {
        if (j >= stages) glib::mbar_wait(empty + 8 * (j % stages), (j / stages - 1) & 1);
    }
    __device__ __forceinline__ void filled(int j) const { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(full + 8 * (j % stages)) : "memory"); }
    __device__ __forceinline__ void wait_full(int j) const { glib::mbar_wait(full + 8 * (j % stages), (j / stages) & 1); }
    __device__ __forceinline__ void let_go(int j) const {
        __syncwarp();
        asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 _, [%0];\n}\n" ::"r"(empty + 8 * (j % stages)), "r"(threadIdx.x & 31) : "memory");
    }
};
// wgmma reads and writes its registers after the instruction: these keep the compiler from moving them before the wait.
__device__ __forceinline__ void keep(float (&d)[2][TILE / 2]) {
#pragma unroll
    for (int i = 0; i < TILE; i++) asm volatile("" : "+f"(d[i / (TILE / 2)][i % (TILE / 2)])::"memory");
}
__device__ __forceinline__ void keep(uint32_t (&a)[2][4][4]) {
#pragma unroll
    for (int i = 0; i < 32; i++) asm volatile("" : "+r"(a[i >> 4][(i >> 2) & 3][i & 3])::"memory");
}
// A stage's products: 128 outputs' weights in registers (two halves of 64), the pairs' 64 values in the stage.
__device__ __forceinline__ void products(float (&d)[2][TILE / 2], uint32_t (&a)[2][4][4], uint32_t pairs, bool first) {
    uint64_t desc[4];
#pragma unroll
    for (int kk = 0; kk < 4; kk++) desc[kk] = glib::sw128_desc(pairs + kk * 32);
    keep(d);
    glib::wg_fence();
    glib::wgmma4_rs(d[0], a[0], desc, !first), glib::wgmma4_rs(d[1], a[1], desc, !first);
}
#endif

// The products by matrices [O, K] in the block layout. What a unit's sums become:
//   ROWS: the plan's pairs' rows of x [rows, K] (a pair's row: its place over k), into y [pairs, O] bf16 in the plan's order: a first product with no gate.
//   GATE: the same rows; the first O / 2 outputs are the gate's and the rest the up's, into y [pairs, O / 2] bf16 the gate's activation (act 1: SiLU, 2: GELU by tanh) times the up's. A warpgroup has 64 outputs of the gate and the same 64
//   of the up, so that a thread holds both sums.
//   SUMS: the plan's pairs' own rows of x [pairs, K], into y [pair][O] fp32 times the pair's weight, a pair at its place among the tokens' choices: a second product, whose slots a token's sum adds.
enum Kind { ROWS, GATE, SUMS };
// Its shape: warpgroups, and the runs of 128 outputs a warpgroup works through a stage (HALVES), its weights in registers a run at a time: a wider unit fetches the pairs' rows less often. Three warpgroups leave no
// registers for a second run.
template <int BITS, int KIND, int W = KIND == ROWS ? 3 : 2, int H = W == 2 ? 2 : 1> struct Block {
    static constexpr bool GATED = KIND == GATE;
    static constexpr int WG = W, HALVES = H, STAGES = 4 + (BITS == 4), STEP = 128 * BITS, HI = 128 * (BITS - 4), BYTES = 4 * STEP + 2 * 128, BLOCKS = 2 * HALVES * WG, UNIT = GATED ? HALVES * WG : BLOCKS;
    static constexpr int PAIRS = TILE * 128, SLOT = PAIRS + (BLOCKS * BYTES + 1023) / 1024 * 1024, TURN = KIND == SUMS ? 4 * 512 : TILE * 64 * 2 * (GATED ? 1 : 2);
    static constexpr int THREADS = Regs<WG>::THREADS, SHARED = 1024 + STAGES * SLOT + WG * TURN + 16 * STAGES;
};
template <int BITS, int KIND, int W = KIND == ROWS ? 3 : 2, int H = W == 2 ? 2 : 1>
__device__ __forceinline__ void block(const uint8_t* data, const uint8_t* scales, int64_t O, int64_t K, const int* plan, const int4* tiles, int E, int k, int act, const __nv_bfloat16* X, const float* wts, void* y) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    using C = Block<BITS, KIND, W, H>;
    using R = Regs<C::WG>;
    constexpr int WG = C::WG, HALVES = C::HALVES, FT = 32 * FETCH, CH = TILE * 8 / FT;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const uint32_t raw = (uint32_t)__cvta_generic_to_shared(smem_raw), base = (raw + 1023) & ~1023u, turn = base + C::STAGES * C::SLOT;
    uint8_t* const sm = smem_raw + (base - raw);
    const Ring ring{base, turn + WG * C::TURN, turn + WG * C::TURN + 8 * C::STAGES, C::SLOT, C::STAGES};
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, blocks = gridDim.x;
    // (RB: a matrix's blocks of 64 outputs; the gate's alone, where there is one)
    const int RA = (int)(O / 64), RB = C::GATED ? RA / 2 : RA, G = (RB + C::UNIT - 1) / C::UNIT, S = (int)(K / 64), U = __ldg(&tiles[0].x) * G;
    const int* const order = plan + 2 + 2 * E;
    if ((int)blockIdx.x >= U) return;
    if (tid == 0) ring.init(FT, 4 * WG);
    __syncthreads();
    if (warp >= 4 * WG) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R::FETCHES));
        const int ft = tid - 128 * WG;
        int row[CH], next[CH];
        int4 tl, tn = __ldg(tiles + 1 + blockIdx.x / G);
        auto rows_of = [&](const int4& t, int (&r)[CH]) {
#pragma unroll
            for (int i = 0; i < CH; i++) {
                const int m = (ft + FT * i) >> 3;
                r[i] = m >= t.z ? -1 : KIND == SUMS ? t.y + m : __ldg(order + t.y + m) / k;
            }
        };
        rows_of(tn, next);
        int j = 0;
        for (int u = blockIdx.x; u < U; u += blocks) {
            const int g = u % G;
            tl = tn;
#pragma unroll
            for (int i = 0; i < CH; i++) row[i] = next[i];
            if (u + blocks < U) {  // (the next unit's rows are asked for now, so that they are here when its first stage is)
                tn = __ldg(tiles + 1 + (u + blocks) / G);
                rows_of(tn, next);
            }
            // The weights' and the scales' bulk copies, two a run of 64 outputs: each is one thread's, the threads spread over the fetching warps and after
            // the rows, for one thread that orders them all is what a stage waits for.
            const int have = min(C::UNIT, RB - g * C::UNIT) * (C::GATED ? 2 : 1), me = (ft >> 5) + FETCH * (ft & 31), r = me >> 1;
            const int64_t rb = (int64_t)tl.x * RA + g * C::UNIT + (C::GATED ? (r >> 1) + (r & 1) * RB : r);
            const int bytes = r >= have ? 0 : me & 1 ? 256 : 4 * C::STEP, off = C::PAIRS + r * C::BYTES + (me & 1) * 4 * C::STEP;
            const uint8_t* const src = (me & 1 ? scales : data) + rb * S * bytes;
            for (int s = 0; s < S; s++, j++) {
                const uint32_t to = ring.at(j), bar = ring.full + 8 * (j % C::STAGES);
                ring.wait_empty(j);
#pragma unroll
                for (int i = 0; i < CH; i++) {
                    const int id = ft + FT * i, m = id >> 3, c = id & 7;
                    glib::cp_async16(to + m * 128 + ((c ^ (m & 7)) << 4), X + (int64_t)(row[i] < 0 ? 0 : row[i]) * K + s * 64 + c * 8, row[i] < 0 ? 0 : 16);
                }
                if (bytes) {
                    asm volatile("mbarrier.expect_tx.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(bytes) : "memory");
                    glib::bulk_g2s(to + off, src + (int64_t)s * bytes, bytes, bar);
                }
                ring.filled(j);
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(R::USES));
    const int wg = tid >> 7, w = warp & 3, ct = tid & 127;
    float d[HALVES][2][TILE / 2];
#pragma unroll
    for (int i = 0; i < HALVES * TILE; i++) d[i / TILE][i / (TILE / 2) % 2][i % (TILE / 2)] = 0.f;
    uint32_t a[2][4][4];
    int j = 0;
    for (int u = blockIdx.x; u < U; u += blocks) {
        for (int s = 0; s < S; s++, j++) {
            ring.wait_full(j);
#pragma unroll
            for (int half = 0; half < HALVES; half++) {
                uint32_t lo[2][4], hi[2][4], sc[2][2];
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    const uint8_t* const p = sm + (ring.at(j) - base) + C::PAIRS + (2 * (HALVES * wg + half) + b) * C::BYTES;
#pragma unroll
                    for (int kk = 0; kk < 4; kk++) {
                        const uint8_t* const step = p + kk * C::STEP;
                        lo[b][kk] = *reinterpret_cast<const uint32_t*>(step + C::HI + (w >> 1) * 256 + lane * 8 + (w & 1) * 4);
                        hi[b][kk] = 0;
                        if (BITS == 5) hi[b][kk] = reinterpret_cast<const uint32_t*>(step)[lane] >> (4 * w);
                        if (BITS == 6) hi[b][kk] = reinterpret_cast<const uint32_t*>(step)[lane + 32 * (w >> 1)] >> (8 * (w & 1));
                    }
#pragma unroll
                    for (int kk = 0; kk < 2; kk++) sc[b][kk] = *reinterpret_cast<const uint32_t*>(p + 4 * C::STEP + kk * 128 + (lane >> 2) * 16 + w * 4);
                }
                if (j || half) {
                    glib::wg_wait<0>();
                    keep(a), keep(d[(half + HALVES - 1) % HALVES]);
                    if (s && half == 0) ring.let_go(j - 1);
                }
#pragma unroll
                for (int b = 0; b < 2; b++)
#pragma unroll
                    for (int kk = 0; kk < 4; kk++) {
                        const uint32_t s0 = __byte_perm(sc[b][kk >> 1], 0, 0x1010), s1 = __byte_perm(sc[b][kk >> 1], 0, 0x3232), l = lo[b][kk], h = hi[b][kk];
                        constexpr int H = BITS - 4;
                        a[b][kk][0] = weights<BITS>(l, h, s0), a[b][kk][2] = weights<BITS>(l >> 4, h >> H, s0);
                        a[b][kk][1] = weights<BITS>(l >> 8, h >> (2 * H), s1), a[b][kk][3] = weights<BITS>(l >> 12, h >> (3 * H), s1);
                    }
                products(d[half], a, ring.at(j), s == 0);
            }
        }
        glib::wg_wait<0>();
        keep(a), keep(d[HALVES - 1]);
        ring.let_go(j - 1);
        const int4 tl = __ldg(tiles + 1 + u / G);
        const int o0 = ((u % G) * C::UNIT + wg * (C::UNIT / WG)) * 64, mine = 16 * w + (lane >> 2), of = 2 * (lane & 3);
#pragma unroll
        for (int half = 0; half < HALVES; half++) {
            // a thread holds outputs `mine` and `mine` + 8 of each of its two blocks of 64, for pairs `of` and `of` + 1 of every eight
            if (KIND == SUMS) {
                // a warp's 16 outputs for 8 pairs at a time, turned in its scratch so that a lane writes four outputs of a pair at once
                float* const tr = reinterpret_cast<float*>(sm + C::STAGES * C::SLOT) + warp * 128;
#pragma unroll
                for (int jn = 0; jn < TILE / 8; jn++) {
                    const int m = 8 * jn + (lane >> 2);
                    const int64_t place = m < tl.z ? __ldg(order + tl.y + m) : -1;
                    const float by = place < 0 ? 0.f : __ldg(wts + place);
#pragma unroll
                    for (int b = 0; b < 2; b++) {
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int c = 0; c < 2; c++) tr[(of + c) * 16 + (lane >> 2) + 8 * h] = d[half][b][4 * jn + 2 * h + c];
                        __syncwarp();
                        const float4 v = reinterpret_cast<const float4*>(tr)[lane];
                        const int o = o0 + 128 * half + 64 * b + 16 * w + 4 * (lane & 3);
                        if (place >= 0 && o < O) *reinterpret_cast<float4*>(static_cast<float*>(y) + place * O + o) = make_float4(v.x * by, v.y * by, v.z * by, v.w * by);
                        __syncwarp();
                    }
                }
                continue;
            }
            // rows of a pair's outputs, 128 of the matrix's or 64 of the activation's, turned in shared memory
            constexpr int EACH = C::GATED ? 64 : 128, LINE = EACH / 8;
            __nv_bfloat16* const out = reinterpret_cast<__nv_bfloat16*>(sm + C::STAGES * C::SLOT + wg * C::TURN);
#pragma unroll
            for (int b = 0; b < (C::GATED ? 1 : 2); b++)
#pragma unroll
                for (int jn = 0; jn < TILE / 8; jn++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int c = 0; c < 2; c++) {
                            float v = d[half][b][4 * jn + 2 * h + c];
                            if (C::GATED) v = (act == 1 ? glib::silu(v) : glib::gelu_tanh(v)) * d[half][1][4 * jn + 2 * h + c];
                            out[(8 * jn + of + c) * EACH + 64 * b + mine + 8 * h] = __float2bfloat16_rn(v);
                        }
            glib::bar_sync<128>(2 + wg);
            const int64_t wide = C::GATED ? O / 2 : O;
#pragma unroll
            for (int i = 0; i < TILE * LINE / 128; i++) {
                const int id = ct + 128 * i, m = id / LINE, o = o0 + EACH * half + (id % LINE) * 8;
                if (m < tl.z && o < wide) *reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(y) + (int64_t)(tl.y + m) * wide + o) = reinterpret_cast<const uint4*>(out)[id];
            }
            glib::bar_sync<128>(2 + wg);
        }
    }
#else
    __trap();  // (Hopper's alone: never launched elsewhere)
#endif
}

// The second product: the plan's pairs' activations a [pairs, I] by their experts' matrices in the row layout (an activation's weights to all H outputs), into part [pair][H] fp32, a pair at its place among
// the tokens' choices, as moe_down_rows writes it. Every activation is multiplied, the zeros too.
//
// The layout holds an activation's weights together, eight outputs to a word, and wgmma wants from a lane four activations' weights to one output. Which output is which row of the product is free, so a lane
// takes from each word the two pairs of outputs that its rows are in the two halves of the warpgroup's 128: one load, two pairs of weights. A warp has one run of 32 outputs. In shared memory the codes of
// the four activations that a warp's lanes read at once lie in different banks: an activation's 16-byte pieces are turned by its number (`turned`), the shorter parts by the order of the activations (`near`).
template <int BITS> struct Down {
    static constexpr int WG = 2, STAGES = BITS == 4 ? 6 : 5, RUNS = 4 * WG, HI = 4 * (BITS - 4), LOW = 16 * RUNS;
    static constexpr int PAIRS = TILE * 128, HIGH = PAIRS + 64 * LOW, SCALE = HIGH + 64 * HI * RUNS, SLOT = (SCALE + 64 * 2 * RUNS + 1023) / 1024 * 1024, TURN = 1024;
    static constexpr int THREADS = Regs<WG>::THREADS, SHARED = 1024 + STAGES * SLOT + 4 * WG * TURN + 16 * STAGES;
};
__device__ __forceinline__ int turned(int n, int piece) { return piece ^ ((n >> 1) & 7); }
__device__ __forceinline__ int near(int n) { return (n & ~7) | ((n >> 1) & 3) | ((n & 1) << 2); }
template <int BITS>
__device__ __forceinline__ void down(const uint8_t* data, const uint8_t* scales, int64_t dstride, int64_t sstride, int I, int H, const int* plan, const int4* tiles, int E, const __nv_bfloat16* A, float* part) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    using C = Down<BITS>;
    using R = Regs<C::WG>;
    constexpr int WG = C::WG, RUNS = C::RUNS, FT = 32 * FETCH;
    static_assert(RUNS == 8, "`turned` turns eight pieces");
    extern __shared__ __align__(128) uint8_t smem_raw[];
    const uint32_t raw = (uint32_t)__cvta_generic_to_shared(smem_raw), base = (raw + 1023) & ~1023u, turn = base + C::STAGES * C::SLOT;
    uint8_t* const sm = smem_raw + (base - raw);
    const Ring ring{base, turn + 4 * WG * C::TURN, turn + 4 * WG * C::TURN + 8 * C::STAGES, C::SLOT, C::STAGES};
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, blocks = gridDim.x, runs = H >> 5;
    const int G = (runs + RUNS - 1) / RUNS, S = (I + 63) / 64, U = __ldg(&tiles[0].x) * G;
    if ((int)blockIdx.x >= U) return;
    if (tid == 0) ring.init(FT, 4 * WG);
    __syncthreads();
    if (warp >= 4 * WG) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R::FETCHES));
        const int ft = tid - 128 * WG;
        const int64_t rstride = (runs * (16 + C::HI) + 15) & ~15;
        int j = 0;
        for (int u = blockIdx.x; u < U; u += blocks) {
            const int4 tl = __ldg(tiles + 1 + u / G);
            const int g = u % G;
            const uint8_t *const d0 = data + tl.x * dstride, *const s0 = scales + tl.x * sstride;
            for (int s = 0; s < S; s++, j++) {
                const uint32_t to = ring.at(j);
                ring.wait_empty(j);
#pragma unroll
                for (int i = 0; i < TILE * 8 / FT; i++) {
                    const int id = ft + FT * i, m = id >> 3, c = id & 7, n = s * 64 + c * 8;
                    const bool live = m < tl.z && n < I;
                    glib::cp_async16(to + m * 128 + ((c ^ (m & 7)) << 4), A + (live ? (int64_t)(tl.y + m) * I + n : 0), live ? 16 : 0);
                }
                // an activation's codes for this unit's outputs: their low four bits, the bits above those, their runs' scales
#pragma unroll
                for (int i = 0; i < 64 * RUNS / FT; i++) {
                    const int id = ft + FT * i, q = id / RUNS, c = id % RUNS, n = s * 64 + q, run = g * RUNS + c;
                    const bool live = n < I && run < runs;
                    glib::cp_async16(to + C::PAIRS + q * C::LOW + 16 * turned(q, c), d0 + (live ? n * rstride + 16 * run : 0), live ? 16 : 0);
                }
                constexpr int HIGHS = 4 * C::HI * RUNS;
#pragma unroll
                for (int i = 0; i < (HIGHS + FT - 1) / FT; i++) {
                    constexpr int EACH = C::HI ? C::HI * RUNS / 16 : 1;
                    const int id = ft + FT * i, q = id / EACH, c = id % EACH, n = s * 64 + q, run = g * RUNS + c * (RUNS / EACH);
                    if (id >= HIGHS) continue;
                    const bool live = n < I && run < runs;
                    glib::cp_async16(to + C::HIGH + near(q) * C::HI * RUNS + 16 * c, d0 + (live ? n * rstride + 16 * runs + C::HI * run : 0), live ? 16 : 0);
                }
                constexpr int QUADS = 64 * RUNS / 4;
#pragma unroll
                for (int i = 0; i < (QUADS + FT - 1) / FT; i++) {
                    const int id = ft + FT * i, q = id / (RUNS / 4), c = id % (RUNS / 4), n = s * 64 + q, run = g * RUNS + 4 * c;
                    const bool live = n < I && run < runs;
                    cp8(to + C::SCALE + id * 8, s0 + (live ? ((int64_t)n * runs + run) * 2 : 0), live ? 8 : 0);
                }
                ring.filled(j);
            }
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(R::USES));
    const int wg = tid >> 7, w = warp & 3, r8 = lane >> 2, c4 = lane & 3;
    const int* const order = plan + 2 + 2 * E;
    const int run = 4 * wg + w;  // the warp's run of 32 outputs; a lane's word of it is r8 / 2, its pairs of that word 2 (r8 mod 2) and the next one
    float d[2][TILE / 2];
#pragma unroll
    for (int i = 0; i < TILE; i++) d[i / (TILE / 2)][i % (TILE / 2)] = 0.f;
    uint32_t a0[2][4][4], a1[2][4][4];
    int held = -1;
    // a stage: its codes decoded into `a` while the stage before it, `was`, multiplies
    auto stage = [&](int j, bool first, uint32_t (&a)[2][4][4], uint32_t (&was)[2][4][4]) {
        ring.wait_full(j);
        const uint8_t* const at = sm + (ring.at(j) - base);
#pragma unroll
        for (int kk = 0; kk < 4; kk++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                uint32_t v[2][2];
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const int n = 16 * kk + 8 * h + 2 * c4 + q;
                    const uint32_t lo = *reinterpret_cast<const uint32_t*>(at + C::PAIRS + n * C::LOW + 16 * (run ^ (c4 | (h << 2))) + 4 * (r8 >> 1)) >> (8 * (r8 & 1));
                    uint32_t hi = 0;
                    if (BITS == 5) hi = *reinterpret_cast<const uint32_t*>(at + C::HIGH + (16 * kk + 8 * h + 4 * q + c4) * C::HI * RUNS + run * C::HI) >> (2 * r8);
                    if (BITS == 6) hi = *reinterpret_cast<const uint32_t*>(at + C::HIGH + (16 * kk + 8 * h + 4 * q + c4) * C::HI * RUNS + run * C::HI + 4 * (r8 >> 2)) >> (4 * (r8 & 3));
                    const uint32_t sc = *reinterpret_cast<const uint16_t*>(at + C::SCALE + (n * RUNS + run) * 2), two = sc | (sc << 16);
                    v[0][q] = weights<BITS>(lo, hi, two), v[1][q] = weights<BITS>(lo >> 4, hi >> (BITS - 4), two);
                }
#pragma unroll
                for (int b = 0; b < 2; b++) a[b][kk][2 * h] = __byte_perm(v[b][0], v[b][1], 0x5410), a[b][kk][2 * h + 1] = __byte_perm(v[b][0], v[b][1], 0x7632);
            }
        products(d, a, ring.at(j), first);
        glib::wg_wait<2>();  // (the stage before's two groups are done)
        keep(was), keep(d);
        if (held >= 0) ring.let_go(held);
        held = j;
    };
    int j = 0;
    for (int u = blockIdx.x; u < U; u += blocks) {
        int s = 0;
        for (; s + 1 < S; s += 2, j += 2) stage(j, s == 0, a0, a1), stage(j + 1, false, a1, a0);
        if (s < S) stage(j, s == 0, a0, a1), j++;
        glib::wg_wait<0>();
        keep(a0), keep(a1), keep(d);
        ring.let_go(held), held = -1;
        // a warp's 32 outputs for 8 pairs at a time, turned in its scratch so that a lane writes four outputs of a pair at once
        const int4 tl = __ldg(tiles + 1 + u / G);
        const int o0 = ((u % G) * RUNS + run) * 32, out = 4 * r8;
        float* const tr = reinterpret_cast<float*>(sm + C::STAGES * C::SLOT) + warp * 256;
#pragma unroll
        for (int jn = 0; jn < TILE / 8; jn++) {
#pragma unroll
            for (int b = 0; b < 2; b++)
#pragma unroll
                for (int h = 0; h < 2; h++)
#pragma unroll
                    for (int c = 0; c < 2; c++) tr[(2 * c4 + c) * 32 + out + 2 * b + h] = d[b][4 * jn + 2 * h + c];
            __syncwarp();
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const int m = 8 * jn + 4 * q + (lane >> 3), o = o0 + 4 * (lane & 7);
                const uint4 v = reinterpret_cast<const uint4*>(tr)[32 * q + lane];
                if (m < tl.z && o < H) *reinterpret_cast<uint4*>(part + (int64_t)__ldg(order + tl.y + m) * H + o) = v;
            }
            __syncwarp();
        }
    }
#else
    __trap();  // (Hopper's alone: never launched elsewhere)
#endif
}
static_assert(Regs<3>::THREADS == 512 && Regs<2>::THREADS == 384, "the launch bounds below");
}  // namespace hx

// The tiles of a plan: {how many, 0, 0, 0}, then each one's expert, first pair in the plan's order and pairs (at most 64).
extern "C" __global__ void __launch_bounds__(1024) experts_tiles(const int* plan, int E, int4* tiles) { glib::moe_wg_tiles_body(plan, E, hx::TILE, tiles); }

extern "C" __global__ void __launch_bounds__(512, 1) experts_up_hopper4(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, int k, const __nv_bfloat16* x, __nv_bfloat16* y) {
    hx::block<4, hx::ROWS>(data, scales, O, K, plan, tiles, E, k, 0, x, nullptr, y);
}
extern "C" __global__ void __launch_bounds__(512, 1) experts_up_hopper5(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, int k, const __nv_bfloat16* x, __nv_bfloat16* y) {
    hx::block<5, hx::ROWS>(data, scales, O, K, plan, tiles, E, k, 0, x, nullptr, y);
}
extern "C" __global__ void __launch_bounds__(512, 1) experts_up_hopper6(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, int k, const __nv_bfloat16* x, __nv_bfloat16* y) {
    hx::block<6, hx::ROWS>(data, scales, O, K, plan, tiles, E, k, 0, x, nullptr, y);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_gated_hopper4(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, int k, int act, const __nv_bfloat16* x, __nv_bfloat16* y) {
    hx::block<4, hx::GATE>(data, scales, O, K, plan, tiles, E, k, act, x, nullptr, y);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_gated_hopper5(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, int k, int act, const __nv_bfloat16* x, __nv_bfloat16* y) {
    hx::block<5, hx::GATE>(data, scales, O, K, plan, tiles, E, k, act, x, nullptr, y);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_gated_hopper6(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, int k, int act, const __nv_bfloat16* x, __nv_bfloat16* y) {
    hx::block<6, hx::GATE>(data, scales, O, K, plan, tiles, E, k, act, x, nullptr, y);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_sums_hopper4(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, const __nv_bfloat16* a, const float* wts, float* slots) {
    hx::block<4, hx::SUMS>(data, scales, O, K, plan, tiles, E, 1, 0, a, wts, slots);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_sums_hopper5(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, const __nv_bfloat16* a, const float* wts, float* slots) {
    hx::block<5, hx::SUMS>(data, scales, O, K, plan, tiles, E, 1, 0, a, wts, slots);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_sums_hopper6(const uint8_t* data, const uint8_t* scales, long long O, long long K, const int* plan, const int4* tiles, int E, const __nv_bfloat16* a, const float* wts, float* slots) {
    hx::block<6, hx::SUMS>(data, scales, O, K, plan, tiles, E, 1, 0, a, wts, slots);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_down_hopper4(const uint8_t* data, const uint8_t* scales, long long data_stride, long long scale_stride, int I, int H, const int* plan,
                                                                          const int4* tiles, int E, const __nv_bfloat16* a, float* part) {
    hx::down<4>(data, scales, data_stride, scale_stride, I, H, plan, tiles, E, a, part);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_down_hopper5(const uint8_t* data, const uint8_t* scales, long long data_stride, long long scale_stride, int I, int H, const int* plan,
                                                                          const int4* tiles, int E, const __nv_bfloat16* a, float* part) {
    hx::down<5>(data, scales, data_stride, scale_stride, I, H, plan, tiles, E, a, part);
}
extern "C" __global__ void __launch_bounds__(384, 1) experts_down_hopper6(const uint8_t* data, const uint8_t* scales, long long data_stride, long long scale_stride, int I, int H, const int* plan,
                                                                          const int4* tiles, int E, const __nv_bfloat16* a, float* part) {
    hx::down<6>(data, scales, data_stride, scale_stride, I, H, plan, tiles, E, a, part);
}
